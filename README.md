# RAPTOR RAG — Interactive Teaching Notebook

An end-to-end, from-scratch implementation of **RAPTOR: Recursive Abstractive
Processing for Tree-Organized Retrieval** (Sarthi et al., arXiv:2401.18059) on
top of LlamaIndex core, with an interactive Gradio app to visualize how the
hierarchical retrieval tree is built and queried.

> The official `llama-index-packs-raptor` is deprecated/unmaintained, so the
> algorithm (UMAP → GMM soft clustering → recursive LLM summarization) is
> implemented explicitly here — every stage is inspectable, which is the point
> of the notebook.

## What it does

1. Upload a PDF (a sample paper is downloaded automatically if you don't supply one).
2. Split it into leaf chunks, then recursively **cluster → summarize → build
   parent nodes** until a root summary emerges — the RAPTOR tree.
3. Persist every node (leaves + summaries) to **Chroma** with `level` /
   `parent_id` / `children_ids` metadata.
4. Visualize the tree (interactive pyvis graph + UMAP-by-level scatter).
5. Retrieve with both paper modes — **collapsed** (top-k over all nodes) and
   **tree traversal** (top-k per layer, descending through children) — with a
   `qwen3-reranker-8b` reranking stage, and highlight exactly which nodes fed an answer.
6. Chat with the document through a Gradio UI embedded in the notebook.

## Two ways to run

**A · The notebook (lecture mode)** — `jupyter notebook raptor_rag.ipynb`.
Every stage explained and inspectable, runnable top-to-bottom.

**B · The standalone app (demo mode)** — no Jupyter required:

```bash
.venv/bin/python app.py        # opens http://127.0.0.1:7860
```

Three tabs, everything visible top to bottom:
1. **Chunk & Preview** — upload a PDF, see every leaf chunk in a table, then the
   GMM clustering of the leaf layer in UMAP space.
2. **Build & Explore** — the recursive cluster→summarize layers with a live log,
   the interactive tree, and retrieval that highlights the retrieved nodes in red.
3. **Chat** — conversational Q&A with the retrieval trace appended to each answer.

`app.py` runs on the shared engine `raptor_core.py`, which mirrors the notebook's
sections 0–10 — keep the two in sync if you change the algorithm.

## Setup

```bash
python3.13 -m venv .venv            # already present in this repo
.venv/bin/python -m ensurepip       # once, if .venv has no pip
.venv/bin/pip install -r requirements.txt
cp .env.example .env              # then paste your OpenRouter key
jupyter notebook raptor_rag.ipynb # lecture mode
# or, without Jupyter:
.venv/bin/python app.py           # demo mode → http://127.0.0.1:7860
```

Files: `raptor_rag.ipynb` (teaching notebook) · `raptor_core.py` (shared
pipeline engine, mirrors notebook §0–10) · `app.py` (standalone Gradio app) ·
`config.py` (all knobs; override via `.env`, e.g. `EMBED_MODEL=qwen/qwen3-embedding-4b`).

**Swapping models:** every component is an OpenRouter model id in `config.py`
(or a matching `.env` line — see `.env.example`): `llm_model` (summarization +
Q&A), `embed_model`, `rerank_model`. No code changes needed; rerun and the
tree rebuilds with the new models on the next build.

Requirements: an [OpenRouter](https://openrouter.ai/keys) API key with access to:

| Model | Role |
|---|---|
| `google/gemini-3.1-flash-lite` | cluster summarization + answer synthesis (fast, non-reasoning — swap via `LLM_MODEL`) |
| `qwen/qwen3-embedding-8b` | embeddings (via OpenRouter's OpenAI-compatible endpoint) |
| `qwen/qwen3-reranker-8b` | retrieval reranking (via OpenRouter's `/rerank` endpoint) |

## Notes

- **Why Chroma and not FAISS?** Tree-traversal retrieval needs metadata
  filtering by tree level; FAISS has no native filter support. This is
  discussed in the notebook.
- **UMAP fallback:** on Python 3.13 / Apple Silicon, if `umap-learn` fails to
  install, set `USE_UMAP = False` in the config cell — the pipeline falls back
  to PCA with the same interface.
- Without an API key, everything up to the LLM-dependent cells still runs
  (ingestion, chunking, clustering, visualization).
