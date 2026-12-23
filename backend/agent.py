"""One bounded Ollama agent with a small read-only analysis toolbox."""

import http.client
import json
import os
import time
from urllib.parse import urlsplit

from backend.assets import CLASSES

DISCLAIMER = (
    "Akademik araştırma prototipi. Çıktılar klinik tanı, tedavi veya aciliyet kararı için kullanılamaz. "
    "Softmax skorları kalibre edilmiş klinik olasılıklar değildir."
)
CAM_NOTE = (
    "Grad-CAM, normal girişte birinci fold modelinin seçtiği sınıfı destekleyen aktivasyonları gösterir. "
    "Kırpma koordinatları kullanılarak harita özgün fotoğrafa hizalanır. Lezyon sınırı doğrulanmamıştır."
)
TEXT = {
    "agreement": "İki mimari aynı seviyeyi öne çıkardı.",
    "adjacent": "İki mimarinin öne çıkardığı seviyeler arasında bir basamak fark var.",
    "large": "İki mimarinin öne çıkardığı seviyeler arasında en az iki basamak fark var.",
    "low_score": "En yüksek ensemble skoru yapılandırılmış araştırma eşiğinin altında.",
    "score_limit": "Skorları beş sınıf arasındaki model dağılımı olarak okuyun.",
    "quality": "Görüntü çözünürlüğü veya parlaklığı, çıktıların yorumlanmasını sınırlayabilir.",
    "retina_limit": "Sistem, girdinin retina fotoğrafı olduğunu doğrulayan bir modele sahip değil.",
    "cam_limit": CAM_NOTE,
    "oof_limit": "Arşivdeki OOF performansı, bu görüntü için kullanılan on checkpoint’li düzenin ölçümü değildir.",
}
TOOLS = {
    "get_analysis": "Read verified predictions, ensemble scores, duration and model versions.",
    "compare_predictions": "Read model disagreement and the score distribution distance.",
    "get_quality_flags": "Read image quality and score flags.",
    "get_gradcam": "Read the real Grad-CAM target and fold for both models.",
    "get_model_metrics": "Read the archived OOF metrics and support.",
    "build_report": "Read the verified Turkish report data and permitted observation identifiers.",
}


def permitted(result, quality):
    distance = result["comparison"]["class_distance"]
    choices = ["agreement" if distance == 0 else "adjacent" if distance == 1 else "large"]
    if result["low_score"]:
        choices.append("low_score")
    if quality["dark"] or quality["low_resolution"]:
        choices.append("quality")
    required = choices.copy()
    choices.extend(("score_limit", "retina_limit", "cam_limit", "oof_limit"))
    return required, choices


def report_from(job, mode, observations, trace, reason=None):
    result = job.result
    return {
        "mode": mode, "reason": reason, "tool_calls": trace,
        "text": [TEXT[key] for key in observations], "disclaimer": DISCLAIMER,
        "ensemble_class": CLASSES[result["ensemble"]["class_id"]],
        "ensemble_score": result["ensemble"]["max_score"],
        "insufficient_evidence": result["low_score"] or job.quality["dark"] or job.quality["low_resolution"],
    }


def tool_schema(name, requires_id):
    params = {"type": "object", "properties": {}, "additionalProperties": False}
    if requires_id:
        params["properties"] = {"analysis_id": {"type": "string"}}
        params["required"] = ["analysis_id"]
    return {"type": "function", "function": {"name": name, "description": TOOLS[name], "parameters": params}}


def tool_value(name, arguments, job, metrics, choices):
    expected = {} if name == "get_model_metrics" else {"analysis_id": job.id}
    if name not in TOOLS or arguments != expected:
        raise ValueError("Araç adı veya analiz kimliği geçersiz.")
    result = job.result
    if name == "get_analysis":
        return {key: result[key] for key in ("models", "ensemble", "seconds", "fold_count")}
    if name == "compare_predictions":
        return {
            **result["comparison"],
            "classes": {model: score["class_id"] for model, score in result["models"].items()},
        }
    if name == "get_quality_flags":
        return {**job.quality, "low_score": result["low_score"], "threshold": result["low_score_threshold"]}
    if name == "get_gradcam":
        return {model: {"asset_id": model, **score["cam"]} for model, score in result["models"].items()}
    if name == "get_model_metrics":
        return {
            "oof_n": metrics["sample_count"],
            "tta_oof_qwk": {key: metrics["modes"]["tta"][key]["qwk"] for key in ("efficientnet", "densenet", "ensemble")},
            "per_class_support": [item["support"] for item in metrics["modes"]["tta"]["ensemble"]["classes"]],
            "limit": TEXT["oof_limit"],
        }
    return {
        "ensemble": result["ensemble"], "class_names": CLASSES,
        "valid_observations": {key: TEXT[key] for key in choices},
    }


def ollama(payload):
    origin = urlsplit(os.environ.get("RETINA_OLLAMA_URL", "http://127.0.0.1:11434"))
    if (
        origin.scheme != "http" or origin.hostname not in {"localhost", "127.0.0.1", "::1"}
        or origin.path not in {"", "/"} or origin.query or origin.fragment or origin.username
    ):
        raise ValueError("Ollama yalnızca yerel HTTP üzerinden kullanılabilir.")
    conn = http.client.HTTPConnection(origin.hostname, origin.port or 11434, timeout=50)
    try:
        model = os.environ.get("RETINA_OLLAMA_MODEL", "qwen2.5:1.5b")
        body = json.dumps({
            "model": model, "stream": False, "keep_alive": "2m",
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 160, "num_gpu": 0, "num_thread": 4},
            **payload,
        })
        conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise OSError("Yerel Ollama modeli kullanılamıyor.")
        return json.loads(response.read(200_000))["message"]
    finally:
        conn.close()


def validated_observations(response, required, choices):
    parsed = json.loads(response["content"])
    if not isinstance(parsed, dict) or set(parsed) != {"observations"}:
        raise ValueError("Agent yanıt şeması geçersiz.")
    keys = parsed["observations"]
    if (
        not isinstance(keys, list) or not all(isinstance(key, str) and key in choices for key in keys)
        or len(keys) != len(set(keys)) or not set(required) <= set(keys)
    ):
        raise ValueError("Agent değerlendirmesi doğrulanamadı.")
    return keys


def evaluate(job, metrics, chat=ollama):
    required, choices = permitted(job.result, job.quality)
    trace = []
    if os.environ.get("RETINA_AGENT_ENABLED", "1") != "1":
        return report_from(job, "fallback", choices, trace, "Yerel agent kapalı.")
    facts = {}
    try:
        for name in TOOLS:
            if job.deleted:
                raise ValueError("Analiz silindi.")
            requires_id = name != "get_model_metrics"
            argument = f" Call it with analysis_id {job.id}." if requires_id else " Call it with no arguments."
            started = time.perf_counter()
            response = chat({
                "tools": [tool_schema(name, requires_id)],
                "messages": [
                    {"role": "system", "content": "Call the supplied tool before answering. Use exactly the given arguments."},
                    {"role": "user", "content": f"Call the {name} tool.{argument}"},
                ],
            })
            calls = response.get("tool_calls", [])
            if len(calls) != 1 or calls[0]["function"]["name"] != name:
                raise ValueError("Agent beklenen araç çağrısını döndürmedi.")
            arguments = calls[0]["function"]["arguments"]
            facts[name] = tool_value(name, arguments, job, metrics, choices)
            trace.append({
                "name": name, "arguments": arguments, "output": facts[name],
                "seconds": round(time.perf_counter() - started, 2),
            })
        schema = {
            "type": "object", "additionalProperties": False, "required": ["observations"],
            "properties": {"observations": {"type": "array", "uniqueItems": True, "items": {"enum": choices}}},
        }
        messages = [
            {"role": "system", "content": (
                "You prepare a Turkish research summary by selecting observation IDs. "
                "Return only JSON with an observations array. Include every required ID. "
                "Add useful context from the permitted IDs. Never add numbers, diagnosis, or treatment."
            )},
            {"role": "user", "content": json.dumps({
                "required": required, "allowed": choices, "verified_tool_results": facts,
            }, ensure_ascii=False)},
        ]
        response = chat({"format": schema, "messages": messages})
        observations = validated_observations(response, required, choices)
        return report_from(job, "agent", observations, trace)
    except (OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException):
        return report_from(
            job, "fallback", choices, trace,
            "Yerel model veya araç çıktısı doğrulanamadı. Rapor doğrulanmış analiz verilerinden oluşturuldu.",
        )
