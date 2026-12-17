"""Central configuration for the RAPTOR pipeline.

Every component is swappable from one place — either edit DEFAULTS below, or
override individual knobs through .env (see .env.example) without touching code:

    LLM_MODEL=deepseek/deepseek-v4.1-flash-1214   # summarization + Q&A
    EMBED_MODEL=qwen/qwen3-embedding-8b           # e.g. qwen/qwen3-embedding-4b
    RERANK_MODEL=qwen/qwen3-reranker-8b

Any model id works as long as OpenRouter serves it: the embedding model goes
through OpenRouter's OpenAI-compatible /embeddings endpoint, the reranker
through /rerank, the LLM through /chat/completions.
"""

import os

from dotenv import load_dotenv

DEFAULTS = dict(
    # ── models (OpenRouter ids) ──
    # gemini-3.1-flash-lite: non-reasoning → ~2-4s per summary (deepseek-v4.1-flash
    # reasons silently and takes 10-30s). Override via LLM_MODEL in .env, e.g.
    # LLM_MODEL=deepseek/deepseek-v4.1-flash-1214 for higher-quality (slower) summaries.
    llm_model="google/gemini-3.1-flash-lite",
    embed_model="qwen/qwen3-embedding-8b",
    rerank_model="qwen/qwen3-reranker-8b",   # the only fast reranker OpenRouter serves (~1s)
    base="https://openrouter.ai/api/v1",
    # ── ingestion ──
    chunk_size=256,          # tokens
    chunk_overlap=50,        # tokens
    # ── tree building (RAPTOR paper defaults, with classroom-scale tweaks) ──
    max_depth=5,
    max_clusters=10,
    gmm_threshold=0.5,
    threshold_step=0.05,
    # ── retrieval ──
    similarity_top_k=8,
    collapsed_fetch_mult=2,  # over-fetch before reranking, then prune
    rerank_top_n=8,
    # ── misc ──
    use_umap=True,           # False → PCA fallback (same interface)
    random_state=42,
    chroma_dir="./chroma_db",
    collection_name="raptor_tree",
)

# .env variable name for each overridable knob
ENV_MAP = {
    "llm_model": "LLM_MODEL",
    "embed_model": "EMBED_MODEL",
    "rerank_model": "RERANK_MODEL",
    "base": "OPENROUTER_BASE",
    "chunk_size": "CHUNK_SIZE",
    "chunk_overlap": "CHUNK_OVERLAP",
    "max_depth": "MAX_DEPTH",
    "max_clusters": "MAX_CLUSTERS",
    "similarity_top_k": "SIMILARITY_TOP_K",
    "rerank_top_n": "RERANK_TOP_N",
    "use_umap": "USE_UMAP",
    "chroma_dir": "CHROMA_DIR",
    "collection_name": "COLLECTION_NAME",
}

_INT_KEYS = {"chunk_size", "chunk_overlap", "max_depth", "max_clusters",
             "similarity_top_k", "rerank_top_n"}
_BOOL_KEYS = {"use_umap"}


def _coerce(key: str, value: str):
    if key in _INT_KEYS:
        return int(value)
    if key in _BOOL_KEYS:
        return value.strip().lower() in ("1", "true", "yes", "on")
    return value


def load_config() -> dict:
    """DEFAULTS overridden by whatever is set in .env (or the environment)."""
    load_dotenv("./.env")
    cfg = dict(DEFAULTS)
    for key, env_name in ENV_MAP.items():
        raw = os.getenv(env_name)
        if raw:
            cfg[key] = _coerce(key, raw)
    return cfg


if __name__ == "__main__":
    for k, v in load_config().items():
        print(f"{k:22s} {v}")
