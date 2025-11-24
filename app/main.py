from fastapi import FastAPI, UploadFile, File, HTTPException
from .model.load_model import load_model
from .model.preprocess import preprocess_image
from utils.inference import predict
from schemas.response import PredictionResponse
import logging

app = FastAPI()

# model will be loaded on startup or on first request; keep None to avoid heavy import-time work
app.state.model = None

LABELS = ["Normal", "Abnormal"]


@app.on_event("startup")
def startup_event():
    try:
        app.state.model = load_model()
        logging.info("Model loaded successfully on startup")
    except Exception as e:
        # Don't crash the app on import/startup; leave model None and load on demand
        logging.exception("Failed to load model on startup: %s", e)
        app.state.model = None


def get_model():
    """Return loaded model, attempt to load if missing."""
    if app.state.model is None:
        try:
            app.state.model = load_model()
        except Exception:
            # propagate so caller can handle
            raise
    return app.state.model


@app.post("/predict", response_model=PredictionResponse)
async def predict_xray(file: UploadFile = File(...)):
    image_bytes = await file.read()

    tensor = preprocess_image(image_bytes)

    try:
        model = get_model()
    except Exception as e:
        # Model couldn't be loaded — return 503 Service Unavailable
        raise HTTPException(status_code=503, detail=f"Model unavailable: {e}")

    result = predict(model, tensor)

    return PredictionResponse(
        prediction=result,
        label=LABELS[result]
    )
