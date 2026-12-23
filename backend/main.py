import json
import os
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.agent import CAM_NOTE, DISCLAIMER
from backend.assistant import SUMMARY, ask
from backend.assets import CLASSES, DATA, ROOT
from backend import demo
from backend.imaging import MAX_BYTES, MAX_SIDE, ImageError, decode
from backend.jobs import ASSETS, Jobs, missing_models
from backend.report import pdf_report

FRONTEND = ROOT / "frontend" / "dist"
NO_STORE = {"Cache-Control": "no-store"}


def metrics_data():
    try:
        return json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "OOF verileri hazırlanmadı.") from exc


@asynccontextmanager
async def lifespan(app):
    app.state.jobs = Jobs()
    app.state.agent_lock = threading.Lock()
    try:
        yield
    finally:
        app.state.jobs.close()


app = FastAPI(title="Retina AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


class AssistantQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.middleware("http")
async def protect_local_requests(request, call_next):
    origin = request.headers.get("origin")
    if origin and request.method in {"POST", "DELETE"}:
        try:
            host = urlsplit(origin).hostname
        except ValueError:
            host = None
        if host not in {"localhost", "127.0.0.1", "::1"}:
            return JSONResponse({"detail": "Bu işlem yerel arayüzden yapılabilir."}, status_code=403)
    if request.url.path == "/analyses" and request.method == "POST":
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:
            return JSONResponse({"detail": "Dosya yükleme boyutu belirtilmeli."}, status_code=411)
        if length < 0 or length > MAX_BYTES + 64 * 1024:
            return JSONResponse({"detail": "Dosya yükleme sınırı aşıldı."}, status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/analyses"):
        response.headers.update(NO_STORE)
    return response


def authorized(request, analysis_id, token):
    job = request.app.state.jobs.get(analysis_id, token if token and token.isascii() else None)
    if job is None:
        raise HTTPException(404, "Analiz bulunamadı.")
    return job


@app.get("/health")
def health():
    missing = missing_models()
    return {
        "status": "ready" if not missing and (DATA / "metrics.json").is_file() else "setup_required",
        "missing_models": missing, "device": "CPU", "class_names": CLASSES,
        "limits": {"bytes": MAX_BYTES, "side": MAX_SIDE}, "disclaimer": DISCLAIMER,
        "ollama_model": os.environ.get("RETINA_OLLAMA_MODEL", "qwen2.5:1.5b"),
    }


@app.get("/models/metrics")
def get_metrics():
    return metrics_data()


@app.get("/models/agent-evaluation")
def get_agent_evaluation():
    path = DATA / "agent-evaluation.json"
    if not path.is_file():
        path = ROOT / "backend" / "agent_evaluation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@app.get("/demo")
def get_demo():
    return [{key: value for key, value in item.items() if key != "digest"} for item in demo.catalog().values()]


@app.get("/demo/{sample_id}")
def get_demo_image(sample_id: str):
    data = demo.image(sample_id)
    if data is None:
        raise HTTPException(404, "Doğrulanmış demo örneği bulunamadı.")
    return Response(data, media_type="image/png", headers=NO_STORE)


@app.post("/analyses", status_code=202)
def create_analysis(request: Request, image: UploadFile = File(...)):
    if missing_models():
        raise HTTPException(503, "Model dosyaları veya çıkarım ortamı eksik.")
    try:
        rgb = decode(image.file.read(MAX_BYTES + 1), image.content_type)
        job = request.app.state.jobs.create(rgb)
    except ImageError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(429, str(exc)) from exc
    return {**job.status_data(), "access_token": job.token}


@app.get("/analyses/{analysis_id}")
def get_analysis(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    return authorized(request, analysis_id, x_analysis_token).status_data()


@app.post("/analyses/{analysis_id}/cancel")
def cancel_analysis(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    job = authorized(request, analysis_id, x_analysis_token)
    request.app.state.jobs.cancel(job)
    return job.status_data()


@app.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    job = authorized(request, analysis_id, x_analysis_token)
    request.app.state.jobs.delete(job)
    return Response(status_code=204)


@app.get("/analyses/{analysis_id}/images/{variant}")
def analysis_image(request: Request, analysis_id: str, variant: str, x_analysis_token: str | None = Header(None)):
    job = authorized(request, analysis_id, x_analysis_token)
    with job.lock:
        filename = ASSETS.get(variant)
        if job.deleted or not filename or (variant in ("efficientnet", "densenet") and job.status != "done"):
            raise HTTPException(404, "Görüntü hazır değil.")
        path = job.path / filename
        if not path.is_file():
            raise HTTPException(404, "Görüntü bulunamadı.")
        return Response(path.read_bytes(), media_type="image/png" if path.suffix == ".png" else "image/jpeg")


def execute_agent(request, job, question, is_report):
    with job.lock:
        if job.deleted or job.status != "done":
            raise HTTPException(409, "Önce gerçek model analizi tamamlanmalı.")
        if job.agent_busy or not request.app.state.agent_lock.acquire(blocking=False):
            raise HTTPException(409, "Yerel agent başka bir rapor hazırlıyor.")
        job.agent_busy = True
        job.agent_progress = {"stage": "prepare", "completed": 0, "total": 0}
        previous = job.chat[-1]["question"] if job.chat and not is_report else ""

    def progress(stage, completed, total):
        with job.lock:
            job.agent_progress = {"stage": stage, "completed": completed, "total": total}

    try:
        reply = ask(job, metrics_data(), question, previous, progress)
        with job.lock:
            if job.deleted:
                raise HTTPException(404, "Analiz silindi.")
            if is_report:
                result = job.result
                reply.update(disclaimer=DISCLAIMER, ensemble_class=CLASSES[result["ensemble"]["class_id"]],
                             ensemble_score=result["ensemble"]["max_score"],
                             insufficient_evidence=result["low_score"] or job.quality["dark"] or job.quality["low_resolution"])
                job.report = reply
            else:
                reply["question"] = question
                job.chat = [*job.chat[-19:], reply]
            if job.saved:
                request.app.state.jobs.persist(job)
            return reply
    finally:
        with job.lock:
            job.agent_busy = False
            job.agent_progress = None
        request.app.state.agent_lock.release()


@app.post("/analyses/{analysis_id}/agent")
def run_agent(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    return execute_agent(request, authorized(request, analysis_id, x_analysis_token), SUMMARY, True)


@app.post("/analyses/{analysis_id}/assistant")
def ask_agent(request: Request, analysis_id: str, body: AssistantQuestion, x_analysis_token: str | None = Header(None)):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Bir soru yazın.")
    return execute_agent(request, authorized(request, analysis_id, x_analysis_token), question, False)


@app.post("/analyses/{analysis_id}/save")
def save_analysis(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    job = authorized(request, analysis_id, x_analysis_token)
    with job.lock:
        if job.deleted or job.status != "done":
            raise HTTPException(409, "Yalnızca tamamlanan analizler kaydedilebilir.")
        request.app.state.jobs.persist(job)
        return job.status_data()


@app.get("/analyses/{analysis_id}/report.pdf")
def download_report(request: Request, analysis_id: str, x_analysis_token: str | None = Header(None)):
    job = authorized(request, analysis_id, x_analysis_token)
    with job.lock:
        if job.deleted or job.status != "done":
            raise HTTPException(409, "Rapor için analiz tamamlanmalı.")
        pdf = pdf_report(job)
    return Response(
        pdf, media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="retina-ai-rapor.pdf"'},
    )


@app.get("/about")
def about():
    return {"disclaimer": DISCLAIMER, "gradcam": CAM_NOTE}


if (FRONTEND / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="ui-assets")


@app.get("/", include_in_schema=False)
def frontend():
    index = FRONTEND / "index.html"
    if not index.is_file():
        raise HTTPException(503, "React arayüzü derlenmedi.")
    return FileResponse(index)
