"""The API. Start it with: python -m uvicorn app.main:app"""

import asyncio
import contextlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.model import BadImage, Classifier

WEIGHTS = Path(__file__).parent.parent / "models" / "trash.pt"
MAX_BYTES = 10 * 1024 * 1024
FORM_OVERHEAD = 10 * 1024  # a multipart upload is slightly larger than its file
TOO_BIG = f"The file is larger than {MAX_BYTES // 1024 // 1024} MB."

# Settings the load test changes, one at a time.
#   INFERFLOW_TORCH_THREADS  CPU threads that one model call may use
#   INFERFLOW_MODE           "concurrent": model calls overlap and compete for cores
#                            "serial": one model call at a time
TORCH_THREADS = int(os.environ.get("INFERFLOW_TORCH_THREADS", "4"))
MODE = os.environ.get("INFERFLOW_MODE", "concurrent")
if MODE not in ("concurrent", "serial"):
    raise ValueError(f"INFERFLOW_MODE must be concurrent or serial, not {MODE!r}")


class Prediction(BaseModel):
    label: str
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Once at startup: loading on every request would dominate its time.
    torch.set_num_threads(TORCH_THREADS)
    app.state.classifier = Classifier(WEIGHTS)
    app.state.turn = asyncio.Lock() if MODE == "serial" else contextlib.nullcontext()
    yield


app = FastAPI(title="InferFlow", lifespan=lifespan)


@app.middleware("http")
async def reject_large_uploads(request: Request, call_next):
    # Refuse by the declared size, before the body is read.
    length = request.headers.get("content-length", "")
    if length.isdecimal() and int(length) > MAX_BYTES + FORM_OVERHEAD:
        return JSONResponse({"detail": TOO_BIG}, status_code=413)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, str | int]:
    return {"status": "ok", "mode": MODE, "torch_threads": torch.get_num_threads()}


@app.post("/predict")
async def predict(file: UploadFile, request: Request) -> Prediction:
    # Checked again because a client can leave the size out.
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, TOO_BIG)
    classifier: Classifier = request.app.state.classifier
    photo = await file.read()
    # Both calls are slow, ordinary code. Run directly, they would freeze the
    # event loop and no other request could make progress.
    try:
        image = await asyncio.to_thread(classifier.preprocess, photo)
    except BadImage as error:
        raise HTTPException(400, str(error)) from error
    async with request.app.state.turn:
        [(label, confidence)] = await asyncio.to_thread(classifier.predict_batch, [image])
    return Prediction(label=label, confidence=confidence)
