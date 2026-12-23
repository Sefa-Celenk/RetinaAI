import numpy as np


def distribution(value):
    result = np.asarray(value, dtype=np.float64)
    if (
        result.shape != (5,)
        or not np.isfinite(result).all()
        or (result < 0).any()
        or not np.isclose(result.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Model beş geçerli sınıf skoru döndürmedi.")
    return result


def summarize(scores):
    values = distribution(scores)
    ordered = sorted(values, reverse=True)
    return {
        "scores": values.tolist(),
        "class_id": int(values.argmax()),
        "max_score": float(ordered[0]),
        "margin": float(ordered[0] - ordered[1]),
    }


def combine(fold_values):
    return summarize(np.mean([distribution(values) for values in fold_values], axis=0))


def compare(first, second):
    distance = abs(first["class_id"] - second["class_id"])
    variation = np.abs(distribution(first["scores"]) - distribution(second["scores"])).sum() / 2
    return {
        "class_distance": distance, "disagrees": distance > 0, "large_disagreement": distance >= 2,
        "distribution_distance": float(variation),
    }
