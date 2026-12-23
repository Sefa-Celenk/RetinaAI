import argparse
import http.client
import os
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn

ROOT = Path(__file__).resolve().parents[1]


def load_local_environment():
    local = ROOT / ".env"
    if local.is_file():
        for line in local.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            key = key.strip()
            if separator and key.startswith("RETINA_"):
                os.environ.setdefault(key, value.strip().strip("\"'"))


def active(host, port, endpoint):
    conn = http.client.HTTPConnection(host, port, timeout=1)
    try:
        conn.request("GET", endpoint)
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def start_ollama():
    if os.environ.get("RETINA_AGENT_ENABLED", "1") != "1":
        return None
    origin = urlsplit(os.environ.get("RETINA_OLLAMA_URL", "http://127.0.0.1:11434"))
    if origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "localhost"}:
        return None
    port = origin.port or 11434
    if active(origin.hostname, port, "/api/version"):
        return None
    ollama = shutil.which("ollama")
    if not ollama:
        print("Ollama bulunamadı. Kural tabanlı yedek rapor kullanılabilir.")
        return None
    env = {
        **os.environ, "OLLAMA_HOST": f"{origin.hostname}:{port}",
        "OLLAMA_NO_CLOUD": "1", "OLLAMA_NOPRUNE": "1", "OLLAMA_NUM_PARALLEL": "1",
    }
    output = ROOT / ".retina" / "ollama.log"
    with output.open("a", encoding="utf-8") as log:
        return subprocess.Popen(
            [ollama, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def open_when_ready(port):
    for _ in range(60):
        if active("127.0.0.1", port, "/health"):
            webbrowser.open(f"http://127.0.0.1:{port}")
            return
        time.sleep(.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    load_local_environment()
    from backend.assets import DATA, prepare
    from backend.jobs import missing_models

    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        raise SystemExit("Ön yüz derlenmedi. README.md içindeki çevrimdışı derleme adımını tamamlayın.")
    if not (DATA / "metrics.json").is_file() or missing_models():
        prepare()
    if missing_models():
        raise SystemExit("Checkpoint veya Python worker ortamı eksik.")
    port = int(os.environ.get("RETINA_PORT", "8000"))
    process = start_ollama()
    try:
        if not args.no_browser:
            threading.Thread(target=open_when_ready, args=(port,), daemon=True).start()
        uvicorn.run("backend.main:app", host="127.0.0.1", port=port, log_level="info")
    finally:
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
