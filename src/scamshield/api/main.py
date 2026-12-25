"""Stage 7: the FastAPI app.

Run from the project root:
    uvicorn scamshield.api.main:app --reload

Then open http://127.0.0.1:8000        (the chat page)
          http://127.0.0.1:8000/docs   (interactive API docs: try the endpoints here)

Privacy: the raw message is never logged. We log only its length, the verdict and cache kind.
"""
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .. import config
from ..pipeline import ScamShieldPipeline
from .schemas import CheckImageResponse, CheckMessageRequest, CheckMessageResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("scamshield.api")


def load_image_detector():
    """Return the image detector, or None when it has not been trained (the text app still works)."""
    try:
        from ..images.detector import ImageDetector

        return ImageDetector()
    except (ImportError, FileNotFoundError) as error:
        logger.info("Image detector not loaded: %s", error)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models are loaded once at startup, not on every request.
    app.state.pipeline = ScamShieldPipeline()
    app.state.image_detector = load_image_detector()
    yield


app = FastAPI(title="Scam Shield", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "text_model": config.TEXT_MODEL,
        "answer_mode": config.ANSWER_MODE,
        "image_detector_loaded": request.app.state.image_detector is not None,
    }


@app.post("/check-message", response_model=CheckMessageResponse)
def check_message(body: CheckMessageRequest, request: Request):
    result = request.app.state.pipeline.check_message(body.text, body.language)
    logger.info("checked message: length=%d verdict=%s cache=%s", len(body.text), result["verdict"], result["cache"])
    return result


@app.post("/check-image", response_model=CheckImageResponse)
def check_image(request: Request, file: UploadFile = File(...)):
    # Validate the upload first, so bad files get the right error even before a model exists.
    data = file.file.read(config.MAX_IMAGE_BYTES + 1)  # never read more than the limit plus one byte
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # not an image, corrupt, or a decompression bomb
        raise HTTPException(status_code=400, detail="Could not read this file as an image.")

    detector = request.app.state.image_detector
    if detector is None:
        raise HTTPException(status_code=503, detail="The image detector is not trained yet (see docs/LEARNING_PATH.md, Stage 5).")
    try:
        result = detector.predict(image)
    except Exception:
        logger.exception("image detector failed")
        raise HTTPException(status_code=500, detail="The image could not be analysed. Please try another image.")
    logger.info("checked image: bytes=%d verdict=%s", len(data), result["verdict"])
    return result


@app.get("/stats")
def stats(request: Request):
    return request.app.state.pipeline.cache.stats


# Must be last: serves web/index.html at "/" without hiding the routes above.
app.mount("/", StaticFiles(directory=config.WEB_DIR, html=True), name="web")
