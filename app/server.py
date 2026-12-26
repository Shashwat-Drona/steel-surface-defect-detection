"""Run with .\run.cmd demo. Only listen on this machine."""
import sys
from pathlib import Path
import webbrowser
import threading

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "src"))
from utils import DATA, MODELS, CLASSES
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image
import uvicorn
from inspection import decode, inspect_image, device

app = FastAPI(title="Lamina surface inspection", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
files = sorted((DATA / "classification/test").glob("*/*.jpg"))
samples = {p.name: p for p in files}
limit = 16 * 1024 * 1024


@app.get("/api/status")
def status():
    return dict(classes=CLASSES, samples=list(samples), device=device,
                ready=all((MODELS / name).is_file() for name in ("classifier.pth", "detector.pt")))


@app.get("/api/sample/{name}")
def sample(name: str):
    if name not in samples:
        raise HTTPException(404, "Sample unavailable")
    return FileResponse(samples[name])


@app.post("/api/inspect", openapi_extra={"requestBody": {"required": True, "content": {
    kind: {"schema": {"type": "string", "format": "binary"}}
    for kind in ("image/png", "image/jpeg", "image/webp")}}})
async def inspect(request: Request, frame: bool = False, threshold: float = Query(.05, ge=.05, le=1)):
    """Send raw image bytes. Boxes contain x1, y1, x2, y2, confidence and class index."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Local requests only")
    if request.headers.get("content-type") not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(415, "Use JPEG, PNG or WebP.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "File exceeds 16 MB.")
        body.extend(chunk)
    try:
        image = await run_in_threadpool(decode, body)
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise HTTPException(422, "Unreadable image. Use JPEG, PNG or WebP up to 16 megapixels.")
    if not status()["ready"]:
        raise HTTPException(503, "Missing trained weights in outputs/models.")
    result = await run_in_threadpool(inspect_image, image, frame)
    result["boxes"] = [b for b in result["boxes"] if b[4] >= threshold]
    result["classes"] = CLASSES
    return result


app.mount("/", StaticFiles(directory=APP / "web", html=True), name="dashboard")

if __name__ == "__main__":
    if "--open" in sys.argv:
        threading.Timer(1.8, webbrowser.open, args=("http://127.0.0.1:8765/",)).start()
    uvicorn.run(app, host="127.0.0.1", port=8765, access_log=False)
