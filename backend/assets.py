"""Validate the supplied experiment archives and derive the published metrics."""

import csv
import hashlib
import io
import json
import math
import os
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RETINA_DATA_DIR", ROOT / ".retina" / "assets"))
CLASSES = ("Yok", "Hafif", "Orta", "Ağır", "İleri")
FOLDS = range(1, 6)
SPECS = {
    "efficientnet": ("EfficientNet_B3_Results.zip", "pth", "EfficientNet-B3"),
    "densenet": ("DenseNet121_Results.zip", "keras", "DenseNet121"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text + "\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"))))


def check_zip(archive):
    entries = archive.infolist()
    require(len(entries) <= 100, "ZIP dosya sayısı sınırı aşıldı.")
    require(
        sum(entry.file_size for entry in entries) <= 700_000_000,
        "Açılmış ZIP boyutu sınırı aşıldı.",
    )
    names = set()
    for entry in entries:
        name = entry.filename
        mode = entry.external_attr >> 16
        require(
            name.isascii()
            and name
            and all(char.isalnum() or char in "._-" for char in name)
            and not name.startswith(".")
            and not entry.is_dir()
            and stat.S_IFMT(mode) in (0, stat.S_IFREG)
            and name.casefold() not in names,
            "ZIP içinde güvenli olmayan dosya yolu veya türü var.",
        )
        names.add(name.casefold())
    require(archive.testzip() is None, "ZIP CRC kontrolü başarısız.")


def split_manifest(archive):
    records = read_csv(archive, "fold_splits.csv")
    require(len(records) == 18_000, "Manifest 18.000 satır içermeli.")
    ids = sorted({record["id_code"] for record in records})
    require(len(ids) == 3600, "Manifest 3.600 benzersiz ID içermeli.")
    labels = {}
    test_folds = {}
    counts = {}
    for fold in FOLDS:
        subset = [row for row in records if int(row["fold"]) == fold]
        require(sorted(row["id_code"] for row in subset) == ids, "Fold kimlikleri uyuşmuyor.")
        roles = {role: set() for role in ("train", "val", "test")}
        counts[fold] = dict(Counter(row["role"] for row in subset))
        require(set(counts[fold]) == set(roles), "Fold rolleri uyuşmuyor.")
        for row in subset:
            key, label, role = row["id_code"], int(row["diagnosis"]), row["role"]
            require(label in range(5) and labels.setdefault(key, label) == label, "Etiket uyuşmuyor.")
            roles[role].add(row["group"])
            if role == "test":
                require(key not in test_folds, "Bir örnek birden çok dış test grubunda.")
                test_folds[key] = fold
        require(
            sum(map(len, roles.values())) == len(set.union(*roles.values())),
            "Bir görüntü grubu aynı fold içinde birden çok role atanmış.",
        )
    require(sorted(test_folds) == ids, "Dış test kapsamı eksik.")
    return ids, np.array([labels[key] for key in ids]), np.array([test_folds[key] for key in ids]), counts


def oof_probabilities(archive, mode, ids, labels, folds):
    records = read_csv(archive, f"oof_{mode}.csv")
    by_id = {record["id_code"]: record for record in records}
    require(len(records) == len(ids) and sorted(by_id) == ids, "OOF kimlikleri uyuşmuyor.")
    rows = [by_id[key] for key in ids]
    probabilities = np.array([[float(row[f"p{i}"]) for i in range(5)] for row in rows])
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all(), "Geçersiz OOF skorları.")
    require(np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0), "OOF toplamı geçersiz.")
    require(np.array_equal(labels, [int(row["diagnosis"]) for row in rows]), "OOF etiketleri uyuşmuyor.")
    require(
        np.array_equal(probabilities.argmax(1), [int(row["prediction"]) for row in rows]),
        "OOF sınıfları uyuşmuyor.",
    )
    for fold in FOLDS:
        with np.load(io.BytesIO(archive.read(f"predictions_fold_{fold}.npz")), allow_pickle=False) as saved:
            indexes = np.flatnonzero(folds == fold)
            require(np.array_equal(indexes, saved["indices"]), "NPZ test indeksi uyuşmuyor.")
            source = saved["probabilities" if mode == "single" else "tta"]
            require(np.allclose(probabilities[indexes], source, atol=1e-14, rtol=0), "CSV/NPZ farkı var.")
    return probabilities


def scores(labels, probabilities):
    pred = probabilities.argmax(1)
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (labels, pred), 1)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    weights = (np.arange(5)[:, None] - np.arange(5)) ** 2
    expected = np.outer(support, predicted) / len(labels)

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(5), where=denominator > 0)

    precision = divide(tp, predicted)
    recall = divide(tp, support)
    f1 = divide(2 * tp, support + predicted)
    return {
        "qwk": float(1 - (weights * matrix).sum() / (weights * expected).sum()),
        "accuracy": float(tp.sum() / len(labels)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "confusion": matrix.tolist(),
        "classes": [
            {"label": label, "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(CLASSES)
        ],
    }


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    metrics = {"sample_count": 3600, "class_names": CLASSES, "modes": {}, "training": {}}
    models = {}
    manifest_bytes = None
    all_probabilities = {"single": {}, "tta": {}}
    for key, (archive_name, extension, display_name) in SPECS.items():
        path = ROOT / archive_name
        destination = DATA / key
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            check_zip(archive)
            current_manifest = archive.read("fold_splits.csv")
            if manifest_bytes is None:
                manifest_bytes = current_manifest
                ids, labels, folds, metrics["splits"] = split_manifest(archive)
            require(current_manifest == manifest_bytes, "İki modelin fold manifestleri farklı.")
            config = json.loads(archive.read("config.json"))
            require(config["size"] == 300 and config["folds"] == 5, "Model yapılandırması uyuşmuyor.")
            models[key] = {
                "name": display_name, "archive": archive_name, "archive_sha256": sha256(path),
                "config": config, "files": {},
            }
            for fold in FOLDS:
                name = f"fold_{fold}.{extension}"
                target = destination / name
                content = archive.read(name)
                with zipfile.ZipFile(io.BytesIO(content)) as checkpoint:
                    require(checkpoint.testzip() is None, f"Checkpoint CRC hatası: {name}")
                    if extension == "keras":
                        require(
                            {"config.json", "metadata.json", "model.weights.h5"} <= set(checkpoint.namelist()),
                            f"Keras checkpoint yapısı eksik: {name}",
                        )
                digest = hashlib.sha256(content).hexdigest()
                if not target.is_file() or sha256(target) != digest:
                    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(content)
                    try:
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                models[key]["files"][name] = {"bytes": len(content), "sha256": digest}
            for mode in all_probabilities:
                values = oof_probabilities(archive, mode, ids, labels, folds)
                all_probabilities[mode][key] = values
                source = json.loads(archive.read(f"oof_metrics_{mode}.json"))
                measured = scores(labels, values)
                require(
                    all(math.isclose(measured[name], value, abs_tol=1e-12) for name, value in source.items()),
                    "Arşiv metrikleri yeniden hesaplanan OOF skorlarıyla uyuşmuyor.",
                )
            metrics["training"][key] = {
                str(fold): [
                    {name: int(value) if name in {"fold", "epoch", "stage"} else float(value)
                     for name, value in row.items()}
                    for row in read_csv(archive, f"history_{fold}.csv")
                ]
                for fold in FOLDS
            }
            metrics["excluded_count"] = len(read_csv(archive, "excluded_conflicting_images.csv"))
    for mode, item in all_probabilities.items():
        left, right = item["efficientnet"], item["densenet"]
        ensemble = (left + right) / 2
        by_fold = [scores(labels[folds == fold], ensemble[folds == fold])["qwk"] for fold in FOLDS]
        metrics["modes"][mode] = {
            **{key: scores(labels, value) for key, value in item.items()},
            "ensemble": scores(labels, ensemble),
            "disagreements": int((left.argmax(1) != right.argmax(1)).sum()),
            "ensemble_fold_qwk": {"mean": float(np.mean(by_fold)), "std": float(np.std(by_fold, ddof=1))},
        }
    inventory = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "models": models}
    save_json(ROOT / "model_inventory.json", inventory)
    save_json(DATA / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    summary = prepare()
    print("Arşivler doğrulandı ve 10 checkpoint hazırlandı.")
    print(json.dumps(summary["modes"]["tta"]["ensemble"] | {"confusion": None, "classes": None}))
