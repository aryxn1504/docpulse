import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DOCPULSE_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.getenv("DOCPULSE_DB_PATH", DATA_DIR / "docpulse.db"))
CORPUS_DIR = BASE_DIR / "sample_corpus"
EVAL_DATASET_PATH = BASE_DIR / "eval_dataset" / "golden_qa.json"
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

EMBEDDER_MODE = os.getenv("DOCPULSE_EMBEDDER", "tfidf").lower()  # "tfidf" | "sbert"
SBERT_MODEL = os.getenv("DOCPULSE_SBERT_MODEL", "all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL = os.getenv("DOCPULSE_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE = int(os.getenv("DOCPULSE_CHUNK_SIZE", "140"))       # words per chunk
CHUNK_OVERLAP = int(os.getenv("DOCPULSE_CHUNK_OVERLAP", "28"))  # overlapping words
RRF_K = int(os.getenv("DOCPULSE_RRF_K", "60"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_MODEL = os.getenv("DOCPULSE_GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("DOCPULSE_GEMINI_MODEL", "gemini-2.5-flash")
