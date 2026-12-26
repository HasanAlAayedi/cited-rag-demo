"""All settings, read from environment variables. Nothing secret lives in code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
SAMPLES_DIR = ROOT / "samples"

# Any OpenAI-compatible endpoint works: Groq, OpenAI, Ollama, llama.cpp...
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")  # e.g. "low" for gpt-oss
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "700"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.18"))

# Limits that keep a public demo safe and inside free plans.
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "4"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "40"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "120"))
MAX_DOCS_PER_VISITOR = int(os.getenv("MAX_DOCS_PER_VISITOR", "3"))
UPLOAD_TTL_MINUTES = int(os.getenv("UPLOAD_TTL_MINUTES", "60"))
QUESTIONS_PER_MINUTE = int(os.getenv("QUESTIONS_PER_MINUTE", "8"))
QUESTIONS_PER_DAY = int(os.getenv("QUESTIONS_PER_DAY", "90"))
