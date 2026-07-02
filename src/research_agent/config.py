"""Central runtime configuration, loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESEARCH_AGENT_",
        env_file=".env",
        extra="ignore",
    )

    # --- LLM provider selection ---
    llm_provider: str = "ollama"  # "ollama" | "groq"
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    small_model: str = "qwen2.5:7b"
    large_model: str = "llama3.1:8b"
    llm_timeout_seconds: float = 180.0
    llm_max_retries: int = 3
    # Ollama defaults to a 2048-token context window, which our schema-heavy
    # structured-output prompts (full JSON Schema + claims/chunks) can exceed,
    # causing silent truncation and empty completions. Raise it explicitly.
    ollama_num_ctx: int = 8192

    # --- Search ---
    tavily_api_key: str = ""
    searxng_url: str = ""
    max_sources_per_iteration: int = 15
    search_results_per_query: int = 6

    # --- Agent loop bounds ---
    max_reflect_iterations: int = 3
    max_critic_iterations: int = 2

    # --- Credibility filter ---
    credibility_threshold: int = 35

    # --- Retrieval ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    retrieval_top_k: int = 8

    # --- Storage ---
    data_dir: Path = Path(".data")

    # --- Observability ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    @property
    def cache_db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "cache.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        path = self.data_dir / "chroma"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


settings = Settings()
