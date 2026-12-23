"""Question-driven local assistant. Numerical statements are rendered from tool evidence."""

import http.client
import json
import os
import re
import time
import unicodedata

from backend.agent import CAM_NOTE, DISCLAIMER, TOOLS, ollama, tool_schema
from backend.assets import CLASSES, SPECS
from backend.predictions import distribution

NAMES = {**{key: spec[2] for key, spec in SPECS.items()}, "ensemble": "Ensemble"}
TOPICS = {
    "scores": "get_analysis", "comparison": "compare_predictions", "folds": "compare_predictions",
    "quality": "get_quality_flags", "gradcam": "get_gradcam", "history": "get_model_metrics",
    "method": "build_report", "limits": "build_report",
}
SUMMARY = "Bu analizi model skorları, alternatif sınıflar, fold değişkenliği, arşiv performansı ve Grad-CAM ile özetle."
BOUNDARY = "Bu istek için klinik tanı, tedavi, aciliyet veya lezyon yorumu verilemez. Asistan araştırma çıktılarının anlamını açıklayabilir."
FOCUS = {
    "scores": ("skor", "puan", "alternatif", "ikinci", "olas", "ensemble", "tahmin", "sinif"),
    "comparison": ("uyus", "farkli", "mimari", "karsilastir", "anlasti", "ayni", "densenet", "efficientnet"),
    "folds": ("fold", "dagilim", "oy", "kararli", "degisken", "sapma"),
    "quality": ("belirsiz", "guven", "kalite", "karanlik", "cozunur", "esik", "margin"),
    "gradcam": ("grad-cam", "gradcam", "harita", "aktivasyon"),
    "history": ("oof", "arsiv", "tarihsel", "performans", "recall", "precision", "qwk", "destek", "f1"),
    "method": ("tta", "hesap", "sure", "teknik", "cihaz"),
    "limits": ("sinir", "klinik", "kalibre"),
}


def normalized(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def topics_for(question, previous=""):
    value = normalized(question)
    if question == SUMMARY or "ozetle" in value:
        return list(TOPICS)
    if re.search(r"\b(nasil tedavi|hangi ilac|hangi damla|ameliyat|doz|teshis koy|acile git|lezyon (nerede|var mi)|kor (olur|kalir))", value):
        return []
    topics = [topic for topic, terms in FOCUS.items() if any(term in value for term in terms)]
    if "history" in topics and "sinif" in value and not re.search(r"skor|tahmin|ensemble", value):
        topics = [topic for topic in topics if topic != "scores"]
    if "fark" in value and not topics:
        topics = ["comparison", "scores"]
    if not topics and previous:
        topics = topics_for(previous)
    return topics or ["scores", "quality"]


def pct(number):
    return "%" + f"{100 * number:.2f}".replace(".", ",")


def delta(number):
    return f"{100 * number:.2f}".replace(".", ",") + " yüzde puan"


def score_evidence(value):
    scores = distribution(value["scores"])
    first, second = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:2]
    return {
        "top": CLASSES[first], "score": float(scores[first]), "alternative": CLASSES[second],
        "alternative_score": float(scores[second]), "margin": float(scores[first] - scores[second]),
    }


def fold_evidence(model):
    scores = model.get("fold_scores")
    if not scores:
        return None
    top_class = model["class_id"]
    values = [distribution(row) for row in scores]
    votes = [int(row.argmax()) for row in values]
    spread = [float(row[top_class]) for row in values]
    return {"votes": [CLASSES[index] for index in votes], "class": CLASSES[top_class],
            "agreement": votes.count(top_class), "min": min(spread), "max": max(spread)}


def named_class(question):
    words = re.findall(r"[a-z]+", normalized(question))
    return next((index for index, label in enumerate(CLASSES) if normalized(label) in words), None)


def evidence_for(job, metrics, question):
    analysis = job.result
    requested = named_class(question)
    selected_class = analysis["ensemble"]["class_id"] if requested is None else requested
    archived = metrics["modes"]["tta"]
    history = {key: archived[key].get("classes", [])[selected_class]
               for key in NAMES if len(archived[key].get("classes", [])) > selected_class}
    scores = {}
    for name, value in {**analysis["models"], "ensemble": analysis["ensemble"]}.items():
        scores[name] = score_evidence(value)
        if requested is not None:
            scores[name].update(requested=CLASSES[requested], requested_score=value["scores"][requested])
    return {
        "scores": scores,
        "comparison": analysis["comparison"],
        "folds": {key: fold_evidence(value) for key, value in analysis["models"].items()},
        "quality": {**job.quality, "low_score": analysis["low_score"], "threshold": analysis["low_score_threshold"]},
        "gradcam": {key: value["cam"] for key, value in analysis["models"].items()},
        "history": {"label": CLASSES[selected_class], "classes": history, "n": metrics["sample_count"]},
        "method": {"device": analysis.get("device", "CPU"), "folds": analysis["fold_count"], "seconds": analysis["seconds"]},
        "limits": DISCLAIMER,
    }


def render_topic(topic, value):
    if topic == "scores":
        return " ".join(
            f"{NAMES[key]} için öne çıkan {item['top']} ({pct(item['score'])}), en yakın alternatif "
            f"{item['alternative']} ({pct(item['alternative_score'])}); fark {delta(item['margin'])}."
            + (f" Sorulan {item['requested']} skoru {pct(item['requested_score'])}." if "requested" in item else "")
            for key, item in value.items()
        )
    if topic == "comparison":
        action = "farklı sınıfları öne çıkardı" if value["disagrees"] else "aynı sınıfı öne çıkardı"
        return (f"İki mimari {action}. Sıralı etiket farkı {value['class_distance']} basamak, "
                f"dağılım farkı {pct(value['distribution_distance'])} (toplam varyasyon uzaklığı).")
    if topic == "folds":
        return " ".join(
            f"{NAMES[key]}: fold skorları bu analizde kayıtlı değil." if item is None else
            f"{NAMES[key]}: {' / '.join(item['votes'])}. Mimari sonucuna {item['agreement']}/{len(item['votes'])} "
            f"fold katıldı. {item['class']} skoru {pct(item['min'])}–{pct(item['max'])} arasında."
            for key, item in value.items()
        )
    if topic == "quality":
        flags = [label for key, label in (("dark", "karanlık"), ("low_resolution", "düşük çözünürlük")) if value.get(key)]
        band = "altında" if value["low_score"] else "üzerinde veya eşikte"
        return (f"Ensemble skoru {pct(value['threshold'])} araştırma eşiğinin {band}. "
                f"Görüntü uyarısı: {', '.join(flags) if flags else 'işaretlenmedi'}. "
                "Yakın sınıf skorları alternatif yorumların ağırlığını artırır. Skorlar klinik güven ölçüsü değildir.")
    if topic == "gradcam":
        return " ".join(
            f"{NAMES[key]}: fold {cam['fold']}, hedef {CLASSES[cam['target_class']]}, "
            f"{'pozitif aktivasyon var' if cam.get('has_signal') else 'pozitif aktivasyon kaydı yok'}."
            for key, cam in value.items()
        ) + " " + CAM_NOTE
    if topic == "history":
        if not value["classes"]:
            return "Bu sınıf için arşiv ölçümü mevcut değil."
        lines = " ".join(
            f"{NAMES[key]} duyarlılık {pct(row['recall'])}, kesinlik {pct(row['precision'])}, F1 {pct(row['f1'])}."
            for key, row in value["classes"].items()
        )
        support = next(iter(value["classes"].values()))["support"]
        return (f"Arşiv OOF TTA, {value['label']} etiketi (destek {support}, arşiv toplamı {value['n']}). "
                f"{lines} Bu toplu ölçüm tek bir görüntünün doğruluğunu göstermez.")
    if topic == "method":
        return (f"{value['device']} üzerinde {value['folds']} fold ve iki mimari kullanıldı. Normal ve yatay çevrilmiş "
                f"görüntü skorları her fold’da ortalandı. İki mimari ensemble’da eşit ağırlıklı. Süre {value['seconds']:.2f} sn.")
    return value


def validated_lead(response, topics):
    parsed = json.loads(response["content"])
    if not isinstance(parsed, dict) or set(parsed) != {"lead", "first"}:
        raise ValueError("Yanıt biçimi doğrulanamadı.")
    lead, first = parsed["lead"], parsed["first"]
    if first not in topics:
        raise ValueError("Araç kanıtı eksik veya bilinmeyen konu var.")
    if not isinstance(lead, str) or not 18 <= len(lead.strip()) <= 300 or "\n" in lead:
        raise ValueError("Açıklama uzunluğu doğrulanamadı.")
    plain = normalized(lead)
    forbidden = (r"\b(iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on|yuzde|hasta|hastalik|tani|teshis|"
                 r"tedavi|ilac|doz|acil|lezyon|kanama|retinopati|kesin|yok|hafif|orta|agir|ileri)\b"
                 r"|\b(mimarlik|mimarlar|hastalik|tedavi|lesion|disease)\w*")
    if re.search(r"[\d%<>\[\]{}+]", lead) or re.search(forbidden, plain):
        raise ValueError("Serbest metinde doğrulanmamış klinik veya sayısal ifade var.")
    if not re.search(r"\b(icin|bu|ve|ile|gore|olarak|gosterir|fark|skor|model|arsiv|harita)\b", plain):
        raise ValueError("Türkçe açıklama doğrulanamadı.")
    return lead.strip(), [first, *(key for key in topics if key != first)]


def ask(job, metrics, question, previous="", notify=lambda *_: None, chat=ollama):
    topics = topics_for(question, previous)
    trace = []
    if not topics:
        return {"mode": "fallback", "reason": "Klinik kapsam sınırı", "text": [BOUNDARY],
                "topics": [], "evidence": {}, "tool_calls": trace, "rejected_output": False}
    evidence = evidence_for(job, metrics, question + " " + previous if previous and topics == topics_for(previous) else question)
    tools = {TOPICS[topic]: [entry for entry in topics if TOPICS[entry] == TOPICS[topic]] for topic in topics}
    rejected = False
    rejected_numeric = False
    reason = None
    lead = ""
    order = topics
    try:
        if os.environ.get("RETINA_AGENT_ENABLED", "1") != "1":
            raise OSError("Yerel model devre dışı.")
        for index, (name, keys) in enumerate(tools.items(), 1):
            if job.deleted:
                raise OSError("Analiz silindi.")
            notify(name, index - 1, len(tools))
            scoped = name != "get_model_metrics"
            arguments = {"analysis_id": job.id} if scoped else {}
            start = time.perf_counter()
            response = chat({"tools": [tool_schema(name, scoped)], "messages": [
                {"role": "system", "content": "Call the requested read-only tool with the exact arguments. Do not answer before calling it."},
                {"role": "user", "content": f"Call {name} with arguments {json.dumps(arguments)}."},
            ]})
            calls = response.get("tool_calls", [])
            if len(calls) != 1 or calls[0]["function"]["name"] != name or calls[0]["function"]["arguments"] != arguments:
                raise ValueError("Model beklenen araç çağrısını doğrulayamadı.")
            trace.append({"name": name, "arguments": arguments, "output": {key: evidence[key] for key in keys},
                          "seconds": round(time.perf_counter() - start, 2)})
            notify(name, index, len(tools))
        notify("compose", len(tools), len(tools))
        schema = {"type": "object", "additionalProperties": False, "required": ["lead", "first"], "properties": {
            "lead": {"type": "string"}, "first": {"enum": topics},
        }}
        qualitative = {
            "scores": "close scores" if evidence["scores"]["ensemble"]["margin"] < .10 else "separated scores",
            "comparison": "different model selections" if evidence["comparison"]["disagrees"] else "matching selections",
            "folds": "inspect votes and spread", "quality": "check image flags and score threshold",
            "gradcam": "interpret as model activation", "history": "separate class-specific archived metrics from the image",
            "method": "combine horizontal input variants and trained folds", "limits": "research prototype scope",
        }
        lens = {
            "scores": "en yüksek skor ile en yakın alternatifin önemi",
            "comparison": "eğitilmiş modellerin çıktılarındaki benzerlik ve farkların anlamı",
            "folds": "model oylarının ve skor aralığının neyi anlattığı",
            "quality": "görüntü kalitesinin ve skor eşiğinin yorum üzerindeki etkisi",
            "gradcam": "aktivasyon haritalarını araştırma bağlamında okuma",
            "history": "arşiv ölçümlerinde etiket desteği ve duyarlılığı birlikte değerlendirme",
            "method": "model geçişlerinin ve fold ortalamasının yöntem içindeki rolü",
            "limits": "araştırma prototipinin kullanım kapsamı",
        }
        context = {"question": question, "previous_question": previous,
                   "tool_evidence_context": {topic: qualitative[topic] for topic in topics}}
        for attempt in range(2):
            instruction = (
                "Write a short natural Turkish introduction to a research analysis answer. You only introduce what "
                "to compare and why it is useful. The server writes all results after your line. Do not claim what "
                "the outcome is. No numeric values, class labels or medical advice. Set first to the most relevant topic key. "
                "Example lead: Alternatifleri değerlendirirken model skorlarının birbirine yakınlığına bakmak yararlıdır. "
                "Example lead for historical questions: Arşiv performansını yorumlarken etiket desteğini ve yakalama oranını birlikte ele alabiliriz."
            )
            if attempt:
                instruction = (
                    "Bir araştırma raporu için doğal Türkçe, kısa bir giriş cümlesi yaz. "
                    "Verilen konuyu okumanın niçin yararlı olduğunu anlat. Sonuç açıklama. Sayı ve sınıf adı kullanma. "
                    "Örnek biçim: Arşiv ölçümlerini değerlendirirken yakalama oranını örnek desteğiyle birlikte incelemek yararlıdır."
                )
                context = {"konu": lens[topics[0]], "first": topics[0], "istek": "lead alanına kısa giriş cümlesi yaz"}
                schema["properties"]["first"] = {"enum": [topics[0]]}
            answer = chat({"format": schema, "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ]})
            try:
                lead, order = validated_lead(answer, topics)
                break
            except (ValueError, KeyError, TypeError):
                rejected = True
                try:
                    draft = json.loads(answer["content"]).get("lead", "")
                    rejected_numeric |= isinstance(draft, str) and bool(re.search(r"[\d%]", draft))
                except (ValueError, KeyError, AttributeError, TypeError):
                    pass
                if attempt:
                    raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, http.client.HTTPException) as exc:
        reason = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else "Yerel model yanıtı kullanılamadı."
    sections = [render_topic(topic, evidence[topic]) for topic in order]
    return {"mode": "agent" if reason is None else "fallback", "reason": reason,
            "text": ([lead] if lead else []) + sections, "topics": order,
            "evidence": {topic: evidence[topic] for topic in order},
            "tool_calls": trace, "rejected_output": rejected, "rejected_numeric": rejected_numeric}
