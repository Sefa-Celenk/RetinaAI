"""Four-page, local research report composed from the completed analysis."""
import io
import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from backend.agent import CAM_NOTE, DISCLAIMER
from backend.assets import CLASSES, SPECS
from backend.assistant import NAMES, delta, pct, score_evidence
from backend.jobs import ASSETS

INK = HexColor("#17343E")
MUTED = HexColor("#4D6670")
TEAL = HexColor("#007B72")
PANEL = HexColor("#EEF6F5")
BORDER = HexColor("#D9E9E7")
SERIES = (HexColor("#087B72"), HexColor("#476F9A"), HexColor("#B56339"))
WIDTH, HEIGHT = A4
LEFT, RIGHT = 43, WIDTH - 43
SPAN = RIGHT - LEFT
FONT, BOLD = "Retina Sans", "Retina Sans Bold"


def register_fonts():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular = fonts / "arial.ttf" if os.name == "nt" else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    bold = fonts / "arialbd.ttf" if os.name == "nt" else regular.with_name("DejaVuSans-Bold.ttf")
    regular = Path(os.environ.get("RETINA_PDF_FONT", regular))
    pdfmetrics.registerFont(TTFont(FONT, str(regular)))
    pdfmetrics.registerFont(TTFont(BOLD, str(bold if bold.is_file() else regular)))


def pdf_report(job):
    register_fonts()
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle("Retina AI Araştırma Raporu")
    result = job.result
    models = result["models"]
    ensemble = score_evidence(result["ensemble"])
    analysis_id = getattr(job, "id", "yerel")
    date = datetime.fromtimestamp(getattr(job, "created", datetime.now().timestamp())).strftime("%d.%m.%Y %H:%M")

    def rect(x, top, width, height, fill=PANEL):
        pdf.setFillColor(fill)
        pdf.roundRect(x, HEIGHT - top - height, width, height, min(10, width / 2, height / 2), fill=1, stroke=0)

    def text(value, x, top, width=SPAN, size=11, color=INK, bold=False):
        style = ParagraphStyle("retina-body", fontName=BOLD if bold else FONT, fontSize=size,
                               leading=size * 1.31, textColor=color)
        item = Paragraph(escape(str(value)), style)
        _, h = item.wrap(width, HEIGHT)
        item.drawOn(pdf, x, HEIGHT - top - h)
        return h

    def fit(value, x, top, width, height, start=11, color=INK):
        for size in range(start, 6, -1):
            style = ParagraphStyle("retina-fit", fontName=FONT, fontSize=size, leading=size * 1.31, textColor=color)
            item = Paragraph(escape(str(value)).replace("\n", "<br/>"), style)
            _, actual = item.wrap(width, height)
            if actual <= height:
                item.drawOn(pdf, x, HEIGHT - top - actual)
                return
        raise ValueError("PDF metni ayrılan sayfa alanına sığmadı.")

    def line(top):
        pdf.setStrokeColor(BORDER)
        pdf.line(LEFT, HEIGHT - top, RIGHT, HEIGHT - top)

    def image(key, x, top, width, height):
        reader = ImageReader(str(job.path / ASSETS[key]))
        w, h = reader.getSize()
        ratio = min(width / w, height / h)
        a, b = w * ratio, h * ratio
        pdf.drawImage(reader, x + (width - a) / 2, HEIGHT - top - (height + b) / 2, a, b)

    def start_page(number, kicker, title, subtitle):
        pdf.setFillColor(TEAL)
        pdf.rect(0, HEIGHT - 7, WIDTH, 7, fill=1, stroke=0)
        text("RETINA AI  /  ARAŞTIRMA RAPORU", LEFT, 31, size=10, color=TEAL, bold=True)
        text(kicker, LEFT, 68, size=11, color=TEAL, bold=True)
        text(title, LEFT, 86, size=29, bold=True)
        text(subtitle, LEFT, 132, size=10, color=MUTED)
        line(160)
        line(775)
        text(f"Analiz {analysis_id}  |  {date}", LEFT, 785, SPAN - 54, 8, MUTED)
        text(f"{number} / 4", RIGHT - 35, 785, 35, 9, TEAL, True)
        text("Akademik araştırma prototipi", LEFT, 803, size=8, color=MUTED)

    start_page(1, "ANALİZ ÖZETİ", "Retina görüntüsü", "Orijinal fundus fotoğrafı ve canlı model çıktılarının özeti")
    rect(LEFT, 184, SPAN, 350, INK)
    image("original", LEFT + 10, 194, SPAN - 20, 330)
    tile_width = (SPAN - 24) / 3
    for index, (title, primary, secondary) in enumerate([
        ("Öne çıkan sınıf", ensemble["top"], pct(ensemble["score"])),
        ("Yakın alternatif", ensemble["alternative"], pct(ensemble["alternative_score"])),
        ("Skor farkı", delta(ensemble["margin"]), "En yüksek iki skor"),
    ]):
        x = LEFT + index * (tile_width + 12)
        rect(x, 554, tile_width, 83)
        text(title, x + 13, 568, tile_width - 26, 9, MUTED, True)
        text(primary, x + 13, 587, tile_width - 26, 13, INK, True)
        text(secondary, x + 13, 614, tile_width - 26, 9, TEAL)
    fit(DISCLAIMER, LEFT, 664, SPAN, 74, color=MUTED)
    pdf.showPage()

    start_page(2, "TAHMİN DAĞILIMLARI", "Model karşılaştırması", "İki mimari ve eşit ağırlıklı ensemble için beş sınıfın skorları")
    all_scores = [models["efficientnet"]["scores"], models["densenet"]["scores"], result["ensemble"]["scores"]]
    for i, name in enumerate(("EfficientNet-B3", "DenseNet121", "Ensemble 50/50")):
        x = LEFT + i * 168
        rect(x, 182, 12, 12, SERIES[i])
        text(name, x + 20, 180, 143, 10, bold=True)
    for idx, label in enumerate(CLASSES):
        top = 216 + idx * 92
        text(label, LEFT, top, size=12, bold=True)
        for model_idx, scores in enumerate(all_scores):
            y = top + 21 + 16 * model_idx
            score = scores[idx]
            rect(LEFT, y, SPAN - 74, 10, PANEL)
            if score > 0:
                rect(LEFT, y, max(1, (SPAN - 74) * score), 10, SERIES[model_idx])
            text(pct(score), RIGHT - 61, y - 2, 61, 9)
    comparison = result["comparison"]
    line(675)
    text("Mimariler arası fark", LEFT, 690, size=12, bold=True)
    text(f"Sınıf mesafesi {comparison['class_distance']} basamak  |  Dağılım uzaklığı {pct(comparison['distribution_distance'])}",
         LEFT, 715, size=10, color=MUTED)
    pdf.showPage()

    start_page(3, "GÖRSEL AÇIKLAMA", "Grad-CAM haritaları", "Orijinal görüntü üzerine hizalanan gerçek aktivasyon katmanları")
    card_w = (SPAN - 14) / 2
    for i, key in enumerate(("efficientnet", "densenet")):
        x = LEFT + i * (card_w + 14)
        cam = models[key]["cam"]
        rect(x, 186, card_w, 303)
        text(SPECS[key][2], x + 13, 200, card_w - 26, 14, bold=True)
        image(key, x + 9, 230, card_w - 18, 195)
        text(f"Fold {cam['fold']}  |  Hedef {CLASSES[cam['target_class']]}", x + 13, 438, card_w - 26, 10, TEAL)
        text("Pozitif aktivasyon var" if cam.get("has_signal") else "Pozitif aktivasyon kaydı yok",
             x + 13, 460, card_w - 26, 9, MUTED)
    rect(LEFT, 515, SPAN, 177)
    image("original", LEFT + 15, 530, 145, 145)
    text("Orijinal referans", LEFT + 177, 540, SPAN - 195, 13, bold=True)
    fit(CAM_NOTE, LEFT + 177, 570, SPAN - 196, 102, 10, MUTED)
    text("Renkler her harita içinde normalize edilir. Haritalar arasında renk şiddeti doğrudan karşılaştırılamaz.",
         LEFT, 714, size=10, color=MUTED)
    pdf.showPage()

    start_page(4, "YORUM VE YÖNTEM", "Araştırma değerlendirmesi", "Agent kaydı, model sınırlamaları ve yerel çalışma bilgileri")
    report = job.report or next(iter(getattr(job, "chat", [])[-1:]), None)
    if report is not None:
        mode = "Yerel LLM" if report["mode"] == "agent" else "Kural tabanlı yedek"
        content = "\n\n".join(report["text"])
        calls = ", ".join(item["name"] for item in report["tool_calls"]) or "Çağrı kaydı yok"
    else:
        mode = "Agent değerlendirmesi alınmadı"
        content = (f"Ensemble lideri {ensemble['top']} ({pct(ensemble['score'])}). "
                   f"En yakın alternatif {ensemble['alternative']} ({pct(ensemble['alternative_score'])}). "
                   f"Mimariler arasındaki sınıf mesafesi {comparison['class_distance']} basamak.")
        calls = "Çağrı kaydı yok"
    rect(LEFT, 181, SPAN, 384)
    text(mode, LEFT + 15, 195, SPAN - 30, 12, TEAL, True)
    fit(content, LEFT + 15, 220, SPAN - 30, 285, 10)
    fit("Araç kaydı: " + calls, LEFT + 15, 515, SPAN - 30, 38, 9, MUTED)
    text("Sınırlamalar ve teknik bilgiler", LEFT, 585, size=14, bold=True)
    versions = []
    for key, value in models.items():
        versions.append(NAMES[key] + " " + ", ".join(f"{name} {number}" for name, number in value["versions"].items()))
    technical = "\n".join([
        DISCLAIMER,
        "Arşiv OOF ölçümleri toplu dış test tahminlerinden gelir. Bu görüntünün doğruluğunu göstermez.",
        f"{result.get('device', 'CPU')}  |  Mimari başına {result['fold_count']} fold  |  Yatay TTA  |  {result['seconds']:.2f} sn",
        *versions,
    ])
    fit(technical, LEFT, 614, SPAN, 137, 10, MUTED)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
