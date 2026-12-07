"""FastAPI service that loads the project's public Q4_K_M GGUF model on CPU."""

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field, field_validator

from pathlib import Path
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    BASE_MODEL_ID,
    CONTEXT_SIZE,
    CORS_ALLOW_ORIGINS,
    CPU_THREADS,
    DEFAULT_SEED,
    GGUF_FILENAME,
    HF_REPO_ID,
    QUANTIZATION,
    REPETITION_PENALTY,
    SYSTEM_PROMPT,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Request body for one independent question and answer."""

    question: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=256, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    seed: int = Field(default=DEFAULT_SEED)

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("question must contain non-whitespace text")
        return question


class ChatResponse(BaseModel):
    """Successful response body for POST /chat."""

    answer: str
    latency_ms: int


class HealthResponse(BaseModel):
    """Model information returned by GET /health."""

    status: Literal["ok"]
    model: str
    base_model: str
    quantization: str


def load_model() -> Llama:
    """Download the public GGUF into the HF cache and load it using the CPU."""

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GGUF_FILENAME,
    )
    logger.info("Loading %s from Hugging Face on CPU", GGUF_FILENAME)

    return Llama(
        model_path=model_path,
        n_ctx=CONTEXT_SIZE,
        n_threads=CPU_THREADS,
        n_gpu_layers=0,
        verbose=False,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once before serving requests, then release it at shutdown."""

    try:
        app.state.model = await asyncio.to_thread(load_model)
    except Exception:
        logger.exception("Could not download or load the Hugging Face GGUF model")
        raise

    app.state.inference_lock = threading.Lock()
    logger.info("Model is ready; CPU threads: %s", CPU_THREADS)
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(
    title="Talk Like Elon API",
    description="CPU-only API for the project's Q4_K_M fine-tuned model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report the model repository and quantization loaded by this service."""

    return HealthResponse(
        status="ok",
        model=HF_REPO_ID,
        base_model=BASE_MODEL_ID,
        quantization=QUANTIZATION,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Generate one answer without retaining conversation history."""

    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="The model is not ready.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": body.question.strip()},
    ]

    started_at = time.perf_counter()
    try:
        # llama.cpp keeps inference state inside the loaded model; serialize calls
        # so simultaneous GUI requests cannot mutate that shared state at once.
        with request.app.state.inference_lock:
            result = model.create_chat_completion(
                messages=messages,
                max_tokens=body.max_new_tokens,
                temperature=body.temperature,
                seed=body.seed,
                repeat_penalty=REPETITION_PENALTY,
            )
    except Exception as error:
        logger.exception("Model inference failed")
        raise HTTPException(
            status_code=500,
            detail="Model inference failed.",
        ) from error

    choices = result.get("choices", [])
    if not choices:
        raise HTTPException(status_code=500, detail="The model returned no answer.")

    answer = choices[0].get("message", {}).get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(status_code=500, detail="The model returned no answer.")

    latency_ms = round((time.perf_counter() - started_at) * 1000)
    return ChatResponse(answer=answer.strip(), latency_ms=latency_ms)

UI_DIR = Path(__file__).resolve().parent.parent / "ui"

if UI_DIR.is_dir():

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/ui/")

    app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")