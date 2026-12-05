from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    # --- secrets (environment only) ---
    groq_api_key: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langsmith_api_key: str = ""
    langsmith_tracing: bool = False
    langsmith_project: str = "insurance-claims-agent"
    tavily_api_key: str = ""

    # --- models (see app/llm/model_registry.py for roles and fallbacks) ---
    model_decision: str = "openai/gpt-oss-120b"
    model_grader: str = "openai/gpt-oss-20b"
    model_hallucination: str = "qwen/qwen3.8-27b"
    model_judge: str = "qwen/qwen3.8-27b"
    model_prompt_guard: str = "meta-llama/llama-prompt-guard-2-86m"
    use_llm_graders: bool = True
    use_prompt_guard_model: bool = True
    prompt_guard_threshold: float = Field(default=0.9, ge=0, le=1)

    # --- workflow ---
    environment: str = "dev"
    workflow_version: str = "1.0.0"
    prompt_version: str = "coverage-v5"
    chunking_version: str = "structure-first-v2"
    max_retries: int = Field(default=2, ge=0)
    max_regenerations: int = Field(default=1, ge=0)
    relevance_threshold: float = Field(default=0.34, ge=0, le=1)
    approval_amount_threshold: float = Field(default=25_000.0, ge=0)

    # --- run-time budget caps (exceeding any of them escalates safely) ---
    max_llm_calls_per_run: int = Field(default=10, ge=1)
    max_tokens_per_run: int = Field(default=80_000, ge=1000)
    max_seconds_per_run: float = Field(default=240.0, ge=5)
    max_tavily_calls_per_run: int = Field(default=2, ge=0)
    graph_recursion_limit: int = Field(default=40, ge=10)

    # --- retrieval ---
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retriever_mode: str = "hybrid"
    dense_weight: float = Field(default=0.3, ge=0, le=1)
    bm25_weight: float = Field(default=0.7, ge=0, le=1)
    retriever_rerank: bool = False
    retrieval_top_k: int = Field(default=6, ge=1)
    evidence_max_chunks: int = Field(default=10, ge=1)
    # Coverage evidence comes from the insurance contract only. Statutes arrive through the
    # regulation step; consumer guidance (procedure) never substitutes for policy language.
    coverage_doc_types: list[str] = Field(default_factory=lambda: ["policy", "endorsement", "notice"])

    # --- OCR (scanned PDFs and photos; PyMuPDF + Tesseract language data) ---
    ocr_enabled: bool = True
    tessdata_dir: str = ""  # empty = auto-detect (TESSDATA_PREFIX, tesseract on PATH, common install paths)
    ocr_language: str = "eng"
    ocr_dpi: int = Field(default=300, ge=72, le=600)
    ocr_min_chars: int = Field(default=20, ge=0)  # a page with less native text than this is OCR'd
    ocr_max_pages: int = Field(default=40, ge=0)  # per uploaded file

    # --- storage paths ---
    data_dir: Path = ROOT / "data"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25" / "bm25.pkl"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.sqlite"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints" / "claims.sqlite"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
