import hmac
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.assets import DATA, FOLDS, ROOT, SPECS, save_json
from backend.imaging import ImageError, overlay, preprocess, write_image
from backend.predictions import combine, compare

logger = logging.getLogger(__name__)
ASSETS = {
    "original": "original.jpg", "prepared": "prepared.png",
    "efficientnet": "efficientnet.jpg", "densenet": "densenet.jpg",
}


class Cancelled(Exception):
    pass


def worker_python(model):
    env_name = f"RETINA_{model.upper()}_PYTHON"
    default = ROOT / ".retina" / ("dense-env" if model == "densenet" else "app-env") / "Scripts" / "python.exe"
    return Path(os.environ.get(env_name, default if default.is_file() else sys.executable))


def missing_models():
    return [
        key for key, (_, extension, _) in SPECS.items()
        if not worker_python(key).is_file()
        or any(not (DATA / key / f"fold_{fold}.{extension}").is_file() for fold in FOLDS)
    ]


@dataclass
class Job:
    id: str
    token: str
    path: Path
    quality: dict
    bounds: tuple
    created: float = field(default_factory=time.time)
    status: str = "queued"
    progress: int = 0
    stage: str = "Sırada"
    error: str | None = None
    result: dict | None = None
    report: dict | None = None
    chat: list = field(default_factory=list)
    agent_busy: bool = False
    agent_progress: dict | None = None
    saved: bool = False
    process: subprocess.Popen | None = None
    cancelled: bool = False
    deleted: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)

    def status_data(self):
        with self.lock:
            return {
                "id": self.id, "status": self.status, "progress": self.progress,
                "stage": self.stage, "error": self.error, "quality": self.quality,
                "result": self.result, "report": self.report, "agent_busy": self.agent_busy,
                "created": self.created, "agent_progress": self.agent_progress, "chat": list(self.chat),
                "saved": self.saved,
            }


class Jobs:
    def __init__(self):
        base = ROOT / ".retina"
        base.mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="session-", dir=base)
        self.path = Path(self.directory.name)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retina-models")
        self.items = {}
        self.lock = threading.RLock()
        self.workers = {}
        self.keep_workers = os.environ.get("RETINA_WORKER_CACHE", "1") == "1"
        self.history = Path(os.environ.get("RETINA_HISTORY_DIR", base / "history"))

    def create(self, rgb):
        prepared, bounds, quality = preprocess(rgb)
        if quality["insufficient"]:
            raise ImageError("Görüntü yeterli görsel bilgi içermiyor. Farklı bir fundus fotoğrafı seçin.")
        with self.lock:
            if sum(not item.saved for item in self.items.values()) >= 20:
                raise ValueError("Yerel oturum sınırı dolu. Önce eski bir analizi silin.")
            job_id = secrets.token_urlsafe(18)
            job = Job(job_id, secrets.token_urlsafe(32), self.path / job_id, quality, bounds)
            job.path.mkdir()
            try:
                write_image(job.path / ASSETS["original"], rgb)
                write_image(job.path / ASSETS["prepared"], prepared)
                np.save(job.path / "input.npy", prepared, allow_pickle=False)
                self.items[job_id] = job
                self.pool.submit(self.run, job, rgb)
            except Exception:
                self.items.pop(job_id, None)
                shutil.rmtree(job.path)
                raise
            return job

    def get(self, job_id, token):
        if not token or not re.fullmatch(r"[A-Za-z0-9_-]{24}", job_id):
            return None
        with self.lock:
            job = self.items.get(job_id)
            if job and not job.deleted and hmac.compare_digest(job.token, token or ""):
                return job
            if job is None:
                return self.restore(job_id, token)
        return None

    def restore(self, job_id, token):
        path = self.history / job_id
        try:
            saved = json.loads((path / "analysis.json").read_text(encoding="utf-8"))
            if not hmac.compare_digest(saved["token_hash"], self.token_hash(token)):
                return None
            job = Job(job_id, token, path, saved["quality"], (), created=saved["created"],
                      status="done", progress=100, stage="Analiz tamamlandı", result=saved["result"],
                      report=saved["report"], chat=saved.get("chat", []), saved=True)
            self.items[job_id] = job
            return job
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @staticmethod
    def token_hash(token):
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    def persist(self, job):
        self.history.mkdir(parents=True, exist_ok=True)
        destination = self.history / job.id
        data = {**job.status_data(), "saved": True, "agent_busy": False, "agent_progress": None,
                "token_hash": self.token_hash(job.token)}
        if destination.is_dir():
            save_json(destination / "analysis.json", data)
        else:
            with tempfile.TemporaryDirectory(dir=self.history) as staging:
                folder = Path(staging) / job.id
                folder.mkdir()
                for name in ASSETS.values():
                    shutil.copyfile(job.path / name, folder / name)
                save_json(folder / "analysis.json", data)
                folder.rename(destination)
        job.saved = True

    def cancel(self, job):
        with job.lock:
            if job.status not in {"queued", "running"}:
                return
            job.cancelled = True
            job.status = "cancelled"
            job.stage = "İptal edildi"
            if job.process and job.process.poll() is None:
                job.process.terminate()

    def delete(self, job):
        with self.lock, job.lock:
            if job.saved:
                archived = self.history / job.id
                if archived.is_dir():
                    shutil.rmtree(archived)
            job.deleted = True
            self.cancel(job)
            self.items.pop(job.id, None)
            if job.process is None and job.path.exists():
                shutil.rmtree(job.path, ignore_errors=True)

    def run_worker(self, job, model, index):
        heat_path = job.path / f"{model}.npy"
        command = [str(worker_python(model)), "-X", "utf8", "-u", "-m", "backend.worker", model]
        result = None
        with job.lock:
            if job.cancelled:
                raise Cancelled()
            job.stage = SPECS[model][2]
            process = self.workers.get(model) if self.keep_workers else None
            if process is not None and process.poll() is not None:
                self.stop_worker(process)
                process = None
            if process is None:
                parameters = ["--serve"] if self.keep_workers else [str(job.path / "input.npy"), str(heat_path)]
                process = subprocess.Popen(
                    command + parameters, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE if self.keep_workers else None,
                    text=True, encoding="utf-8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if self.keep_workers:
                    self.workers[model] = process
            job.process = process
        diagnostics = []
        succeeded = False
        try:
            if self.keep_workers:
                process.stdin.write(json.dumps({"image": str(job.path / "input.npy"), "heatmap": str(heat_path)}) + "\n")
                process.stdin.flush()
            for line in iter(process.stdout.readline, ""):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    diagnostics.append(line.strip())
                    diagnostics = diagnostics[-12:]
                    continue
                if event.get("event") == "fold":
                    with job.lock:
                        job.progress = 5 + 9 * (index * 5 + int(event["fold"]))
                if event.get("event") == "result":
                    result = event
                    break
                if event.get("event") == "error":
                    break
            code = process.poll() if self.keep_workers else process.wait()
            if job.cancelled:
                raise Cancelled()
            if code not in (None, 0) or result is None or not heat_path.is_file():
                logger.error("%s worker failed (%s)\n%s", model, code, "\n".join(diagnostics))
                raise RuntimeError(f"{SPECS[model][2]} çıkarımı tamamlanamadı. Servis kaydını kontrol edin.")
            succeeded = True
            return result
        finally:
            if not self.keep_workers or not succeeded:
                self.workers.pop(model, None)
                self.stop_worker(process)
            with job.lock:
                job.process = None

    @staticmethod
    def stop_worker(process):
        if process.poll() is None:
            process.kill()
            process.wait()
        with suppress(OSError):
            if process.stdin is not None:
                process.stdin.close()
        with suppress(OSError):
            process.stdout.close()

    def run(self, job, rgb):
        start = time.perf_counter()
        try:
            with job.lock:
                if job.cancelled:
                    raise Cancelled()
                job.status, job.stage, job.progress = "running", "Ön işleme tamamlandı", 5
            results = {}
            for index, model in enumerate(SPECS):
                result = self.run_worker(job, model, index)
                with job.lock:
                    if job.cancelled:
                        raise Cancelled()
                    heat = np.load(job.path / f"{model}.npy", allow_pickle=False)
                    write_image(job.path / ASSETS[model], overlay(rgb, job.bounds, heat))
                    results[model] = {
                        **result["prediction"], "cam": result["cam"], "versions": result["versions"],
                        "seconds": result["seconds"], "fold_scores": result["fold_scores"],
                    }
            left, right = (results[key] for key in SPECS)
            ensemble = combine([left["scores"], right["scores"]])
            threshold = float(os.environ.get("RETINA_LOW_SCORE", "0.60"))
            with job.lock:
                if job.cancelled:
                    raise Cancelled()
                job.result = {
                    "models": results, "ensemble": ensemble, "comparison": compare(left, right),
                    "seconds": round(time.perf_counter() - start, 2), "fold_count": 5,
                    "device": "CPU", "tta": True, "low_score_threshold": threshold,
                    "low_score": ensemble["max_score"] < threshold,
                }
                job.status, job.stage, job.progress = "done", "Analiz tamamlandı", 100
        except Cancelled:
            pass
        except Exception as exc:
            logger.exception("Inference failed")
            with job.lock:
                if not job.cancelled:
                    job.status, job.stage = "failed", "Analiz başarısız"
                    job.error = str(exc) if isinstance(exc, RuntimeError) else "Model çalıştırılırken hata oluştu."
        finally:
            with job.lock:
                if job.deleted:
                    shutil.rmtree(job.path, ignore_errors=True)
                else:
                    for filename in ("input.npy", "efficientnet.npy", "densenet.npy"):
                        (job.path / filename).unlink(missing_ok=True)

    def close(self):
        with self.lock:
            for job in self.items.values():
                self.cancel(job)
        self.pool.shutdown(wait=True, cancel_futures=True)
        for process in self.workers.values():
            self.stop_worker(process)
        self.directory.cleanup()
