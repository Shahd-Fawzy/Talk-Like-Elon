"""Runtime configuration for the Talk Like Elon API."""

import os


HF_REPO_ID = os.getenv(
    "HF_REPO_ID",
    "adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF",
)
GGUF_FILENAME = os.getenv("GGUF_FILENAME", "talk-like-elon-Q4_K_M.gguf")
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct"
QUANTIZATION = "Q4_K_M"

SYSTEM_PROMPT = (
    "You are Elon Musk answering an interview question. "
    "Answer in his voice: direct, technical, optimistic about the future, "
    "with first-principles reasoning and an occasional dry joke."
)

CONTEXT_SIZE = 4096
REPETITION_PENALTY = 1.15
DEFAULT_SEED = 42
CPU_THREADS = max(1, os.cpu_count() or 1)

# Codespaces URLs can change, so allow the GUI origin to be configured at runtime.
# The default supports the project's public Codespaces UI while credentials remain off.
CORS_ALLOW_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
]
