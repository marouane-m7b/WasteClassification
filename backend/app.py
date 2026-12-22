from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from .model import load_model
from .preprocessing import prepare_image


MAX_UPLOAD_BYTES = 8 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.model_info = load_model()
    yield


app = FastAPI(title="Waste Classification", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.model_info


@app.post("/predict")
def predict(request: Request, file: Annotated[UploadFile, File()]):
    started = perf_counter()
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Le fichier dépasse 8 Mio.")
    if not content:
        raise HTTPException(status_code=422, detail="Le fichier est vide.")
    try:
        image = prepare_image(content)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    classes = request.app.state.model_info["classes"]
    with torch.inference_mode():
        probabilities = request.app.state.model(image).softmax(dim=1).squeeze(0).tolist()
    distribution = sorted(
        ({"class": label, "probability": probability}
         for label, probability in zip(classes, probabilities, strict=True)),
        key=lambda item: item["probability"],
        reverse=True,
    )
    winner = distribution[0]
    return {
        "predicted_class": winner["class"],
        "confidence": winner["probability"],
        "top_3": distribution[:3],
        "probabilities": distribution,
        "processing_ms": round((perf_counter() - started) * 1000, 1),
    }
