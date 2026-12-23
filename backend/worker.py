"""Run one architecture at a time in its own CPU environment."""

import argparse
import json
import os
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np

from backend.assets import DATA, FOLDS
from backend.predictions import combine, distribution


def emit(event, **data):
    print(json.dumps({"event": event, **data}, allow_nan=False), flush=True)


def versioned(path):
    stamp = path.stat()
    return path, stamp.st_size, stamp.st_mtime_ns


@lru_cache(maxsize=5)
def torch_weights(path, size, modified):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=5)
def keras_model(path, size, modified):
    from tensorflow import keras
    keras.backend.clear_session()
    return keras.models.load_model(path, compile=False, safe_mode=True)


@lru_cache(maxsize=1)
def configure_tensorflow():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(min(6, os.cpu_count() or 1))
    tf.config.threading.set_inter_op_parallelism_threads(2)


def efficientnet(image, input_path, want_cam, cache=False):
    import timm
    import torch

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0) / 255 - mean) / std
    model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=5, drop_rate=0.4)
    model.eval()
    heat = target = None
    results = []
    single_scores = []
    load = torch_weights if cache else torch_weights.__wrapped__
    for fold in FOLDS:
        checkpoint = load(*versioned(input_path / f"fold_{fold}.pth"))
        if checkpoint["fold"] != fold or checkpoint["model_name"] != "efficientnet_b3" or checkpoint["image_size"] != 300:
            raise ValueError("EfficientNet checkpoint üstverisi uyuşmuyor.")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        with torch.no_grad():
            normal = model(x).float().softmax(1)
            flipped = model(x.flip(-1)).float().softmax(1)
            values = ((normal + flipped) / 2)[0].numpy()
            single_scores.append(distribution(normal[0].numpy()).tolist())
        results.append(distribution(values))
        if fold == 1 and want_cam:
            captured = []
            handle = model.conv_head.register_forward_hook(lambda module, inputs, output: captured.append(output))
            try:
                logits = model(x)
                target = int(logits[0].argmax().item())
                activation = captured[0]
                grad, = torch.autograd.grad(logits[0, target], activation)
                cam = (activation * grad.mean((2, 3), keepdim=True)).sum(1).relu()[0]
                heat = cv2.resize(cam.detach().numpy(), (300, 300))
                heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
            finally:
                handle.remove()
        emit("fold", fold=fold)
    return results, single_scores, heat, target, {"torch": str(torch.__version__), "timm": timm.__version__}


def densenet(image, input_path, want_cam, cache=False):
    import tensorflow as tf
    from tensorflow import keras

    configure_tensorflow()
    x = keras.applications.densenet.preprocess_input(tf.cast(image[None], tf.float32))
    heat = target = None
    results = []
    single_scores = []
    load = keras_model if cache else keras_model.__wrapped__
    for fold in FOLDS:
        model = load(*versioned(input_path / f"fold_{fold}.keras"))
        normal = tf.nn.softmax(tf.cast(model(x, training=False), tf.float32), axis=1)
        flipped = tf.nn.softmax(tf.cast(model(tf.reverse(x, axis=[2]), training=False), tf.float32), axis=1)
        single_scores.append(distribution(normal[0].numpy()).tolist())
        results.append(distribution(((normal + flipped) / 2)[0].numpy()))
        if fold == 1 and want_cam:
            base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
            activation = base(x, training=False)
            with tf.GradientTape() as tape:
                tape.watch(activation)
                logit = model.get_layer("classifier")(model.get_layer("gap")(activation))
                target = int(tf.argmax(logit[0]).numpy())
                score = logit[0, target]
            grad = tape.gradient(score, activation)
            a = tf.cast(activation[0], tf.float32)
            g = tf.cast(grad[0], tf.float32)
            cam = tf.nn.relu(tf.reduce_sum(a * tf.reduce_mean(g, axis=[0, 1]), axis=-1))
            heat = cv2.resize(cam.numpy(), (300, 300))
            heat = heat / (heat.max() + 1e-8)
        del model
        emit("fold", fold=fold)
    return results, single_scores, heat, target, {"tensorflow": tf.__version__, "keras": keras.__version__}


def process_image(model, image, heatmap, want_cam, cache=False):
    start = time.perf_counter()
    rgb = np.load(image, allow_pickle=False)
    if rgb.shape != (300, 300, 3) or rgb.dtype != np.uint8:
        raise ValueError("Worker 300 × 300 RGB görüntü bekliyor.")
    predict = efficientnet if model == "efficientnet" else densenet
    folds, single, heat, target, versions = predict(rgb, DATA / model, want_cam, cache)
    info = None
    if heat is not None:
        if heat.shape != (300, 300) or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1.00001:
            raise ValueError("Grad-CAM geçerli bir harita üretmedi.")
        np.save(heatmap, np.clip(heat, 0, 1), allow_pickle=False)
        info = {"fold": 1, "target_class": target, "has_signal": bool(heat.max() > 0), "tta": False}
    emit(
        "result", prediction=combine(folds), cam=info, versions=versions,
        fold_scores=[values.tolist() for values in folds], single_fold_scores=single,
        seconds=round(time.perf_counter() - start, 3),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("efficientnet", "densenet"))
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("heatmap", type=Path, nargs="?")
    parser.add_argument("--no-cam", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                process_image(args.model, Path(request["image"]), Path(request["heatmap"]), True, cache=True)
            except Exception:
                traceback.print_exc()
                emit("error")
                return
    elif args.image is not None and args.heatmap is not None:
        process_image(args.model, args.image, args.heatmap, not args.no_cam)
    else:
        parser.error("image and heatmap are required without --serve")


if __name__ == "__main__":
    main()
