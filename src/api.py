"""
api.py — FastAPI NER inference server
======================================
Serves named entity recognition via a REST API.
Supports both spaCy and transformer backends, selectable per-request.

Run:
    uvicorn src.api:app --reload
    uvicorn src.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                       → welcome + model info
    GET  /health                 → liveness probe
    GET  /labels                 → list entity labels per backend
    POST /predict                → single text NER
    POST /predict/batch          → multi-text NER
    POST /predict/compare        → side-by-side spaCy vs transformer
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

# ── Model registry ────────────────────────────────────────────────────────────

# Paths / model IDs can be overridden via environment variables
SPACY_MODEL_PATH   = os.getenv("SPACY_MODEL", "en_core_web_sm")
HF_MODEL_NAME      = os.getenv("HF_MODEL",    "dslim/bert-base-NER")

_spacy_ner   = None
_transformer = None


def get_spacy():
    global _spacy_ner
    if _spacy_ner is None:
        from src.spacy_ner import SpacyNER
        _spacy_ner = SpacyNER(SPACY_MODEL_PATH)
    return _spacy_ner


def get_transformer():
    global _transformer
    if _transformer is None:
        from src.transformer_ner import TransformerNER
        _transformer = TransformerNER(HF_MODEL_NAME)
    return _transformer


# ── Lifespan (pre-warm models on startup) ─────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Pre-load models at startup so first requests aren't slow."""
    get_spacy()
    # Transformer model is large — only pre-load if env var is set
    if os.getenv("PRELOAD_TRANSFORMER", "0") == "1":
        get_transformer()
    yield
    # (cleanup on shutdown if needed)


# ── App init ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="NER API",
    description=(
        "Named Entity Recognition API — supports spaCy and "
        "HuggingFace transformer backends."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────

Backend = Literal["spacy", "transformer"]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000, examples=["Apple released iOS 18."])
    backend: Backend = Field("spacy", description="'spacy' or 'transformer'")

    @field_validator("text")
    @classmethod
    def no_blank_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    backend: Backend = "spacy"

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v: list[str]) -> list[str]:
        for text in v:
            if not text.strip():
                raise ValueError("texts list must not contain blank strings")
        return v


class CompareRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)


class EntityOut(BaseModel):
    text: str
    label: str
    start_char: int
    end_char: int
    score: float | None = None


class PredictResponse(BaseModel):
    text: str
    entities: list[EntityOut]
    model: str
    entity_count: int
    latency_ms: float


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_texts: int
    total_entities: int
    latency_ms: float


class CompareResponse(BaseModel):
    text: str
    spacy: list[EntityOut]
    transformer: list[EntityOut]
    latency_ms: float


class LabelsResponse(BaseModel):
    spacy: list[str]
    transformer: list[str]


class HealthResponse(BaseModel):
    status: str
    spacy_model: str
    transformer_model: str
    spacy_loaded: bool
    transformer_loaded: bool


# ── Helpers ───────────────────────────────────────────────────────────────────

def _result_to_response(result, latency_ms: float) -> PredictResponse:
    """Convert NERResult / TransformerNERResult to API response schema."""
    entities = []
    for e in result.entities:
        d = e.to_dict()
        entities.append(EntityOut(
            text=d["text"],
            label=d["label"],
            start_char=d["start_char"],
            end_char=d["end_char"],
            score=d.get("score"),
        ))
    return PredictResponse(
        text=result.text,
        entities=entities,
        model=result.model,
        entity_count=result.entity_count,
        latency_ms=round(latency_ms, 2),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["meta"])
def root():
    """Welcome message and available backends."""
    return {
        "message": "NER API is running",
        "backends": {
            "spacy":       SPACY_MODEL_PATH,
            "transformer": HF_MODEL_NAME,
        },
        "endpoints": {
            "predict":         "POST /predict",
            "predict_batch":   "POST /predict/batch",
            "compare":         "POST /predict/compare",
            "labels":          "GET  /labels",
            "health":          "GET  /health",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    """Liveness probe — returns model load status."""
    return HealthResponse(
        status="ok",
        spacy_model=SPACY_MODEL_PATH,
        transformer_model=HF_MODEL_NAME,
        spacy_loaded=_spacy_ner is not None,
        transformer_loaded=_transformer is not None,
    )


@app.get("/labels", response_model=LabelsResponse, tags=["meta"])
def labels():
    """Return entity label sets for each backend."""
    return LabelsResponse(
        spacy=get_spacy().labels,
        transformer=get_transformer().labels,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest):
    """
    Run NER on a single text string.

    - **text**: The text to analyse (max 10 000 chars)
    - **backend**: `"spacy"` (default, fast) or `"transformer"` (more accurate)
    """
    t0 = time.perf_counter()
    try:
        if request.backend == "spacy":
            result = get_spacy().predict(request.text)
        else:
            result = get_transformer().predict(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000
    return _result_to_response(result, latency_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(request: BatchPredictRequest):
    """
    Run NER on a list of texts (up to 100).

    - **texts**: List of text strings
    - **backend**: `"spacy"` or `"transformer"`
    """
    t0 = time.perf_counter()
    try:
        if request.backend == "spacy":
            results = get_spacy().predict_batch(request.texts)
        else:
            results = get_transformer().predict_batch(request.texts)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000
    responses = [_result_to_response(r, 0.0) for r in results]
    total_entities = sum(r.entity_count for r in responses)
    return BatchPredictResponse(
        results=responses,
        total_texts=len(results),
        total_entities=total_entities,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/compare", response_model=CompareResponse, tags=["inference"])
def predict_compare(request: CompareRequest):
    """
    Run both spaCy and transformer NER on the same text and return side-by-side results.
    Useful for comparing model outputs.
    """
    t0 = time.perf_counter()
    try:
        spacy_result = get_spacy().predict(request.text)
        transformer_result = get_transformer().predict(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000

    def to_entity_out(e) -> EntityOut:
        d = e.to_dict()
        return EntityOut(
            text=d["text"],
            label=d["label"],
            start_char=d["start_char"],
            end_char=d["end_char"],
            score=d.get("score"),
        )

    return CompareResponse(
        text=request.text,
        spacy=[to_entity_out(e) for e in spacy_result.entities],
        transformer=[to_entity_out(e) for e in transformer_result.entities],
        latency_ms=round(latency_ms, 2),
    )


# ── Dev entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
