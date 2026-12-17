<div align="center">

# 🌳 RAPTOR RAG

**An interactive, from-scratch implementation of RAPTOR — Recursive Abstractive Processing for Tree-Organized Retrieval — with a visual Gradio app that shows every stage of the tree being built.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.14-4C78A8)
![Chroma](https://img.shields.io/badge/Chroma-Vector%20DB-FF6445)
![Gradio](https://img.shields.io/badge/Gradio-6.x-FF7C00)
![OpenRouter](https://img.shields.io/badge/Models-OpenRouter-6366F1)
[![Paper](https://img.shields.io/badge/Paper-arXiv%202401.18059-b31b1b)](https://arxiv.org/abs/2401.18059)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="docs/demo-tree.png" alt="RAPTOR tree built from Attention Is All You Need — 49 leaf chunks clustered and summarized up to a root; nodes retrieved for a thematic query are highlighted in red" width="880">

*The RAPTOR tree built from **Attention Is All You Need** — 49 leaf chunks → 2 summary clusters → root — with the nodes retrieved for a thematic query highlighted in red.*

</div>

---

## ✨ Features

- 🌳 **Real RAPTOR tree construction** — UMAP dimensionality reduction → Gaussian Mixture Model soft clustering with BIC-selected `k` → recursive LLM summarization into parent nodes, exactly as described in the paper (with documented classroom-scale tweaks).
- 👀 **Everything is visible** — leaf chunks in a table, the GMM clustering of the leaf layer in UMAP space, a per-layer build log, and an interactive tree graph where retrieved nodes light up in red.
- 🔀 **Both retrieval modes from the paper** — *collapsed tree* (top-k over all nodes) and *tree traversal* (top-k per layer, descending through children), both augmented with a cross-encoder reranker.
- 🔁 **Custom reranker postprocessor** for OpenRouter's `/rerank` endpoint — a ~30-line `BaseNodePostprocessor` subclass that plugs into any LlamaIndex pipeline.
- 🎛️ **Every component swappable via `.env`** — LLM, embedding model, reranker, chunk size, top-k… no code changes.
- ⚡ **Fast by design** — parallel per-layer summarization, embedding reuse across stages, and a non-reasoning default LLM (~24s tree build for a full paper).
- 📓 **Two ways to run** — a step-by-step teaching notebook *and* a standalone Gradio app.

## 🏗️ How it works

```mermaid
flowchart TD
    A[📄 PDF upload] --> B[✂️ Leaf chunks — level 0]
    B --> C[🔢 Embed — qwen3-embedding-8b]
    C --> D[📉 UMAP → 2D]
    D --> E[🧩 GMM soft clustering, k chosen by BIC]
    E --> F[✍️ LLM summarizes each cluster]
    F --> G{one root<br/>or depth cap?}
    G -- no --> C
    G -- yes --> H[(💾 Chroma — every node with<br/>level / parent_id / children_ids)]
    H --> I[🔍 Collapsed retrieval<br/>top-k over all nodes]
    H --> J[🧗 Tree-traversal retrieval<br/>top-k per layer]
    I --> K[🔁 qwen3-reranker]
    J --> K
    K --> L[💬 Answer synthesis + citations]
```

## 🚀 Quickstart

```bash
# 1. clone & enter
git clone https://github.com/sourangshupal/llama-raptor.git
cd llama-raptor

# 2. environment
python3.13 -m venv .venv
.venv/bin/python -m ensurepip          # once, if your venv ships without pip
.venv/bin/pip install -r requirements.txt

# 3. add your OpenRouter key  (https://openrouter.ai/keys)
cp .env.example .env
```

**▶ Run the app** (demo mode — no Jupyter needed):

```bash
.venv/bin/python app.py
```

Then open **http://127.0.0.1:7860** — upload a PDF in tab 1 and watch the tree get built.

**▶ Or run the notebook** (lecture mode):

```bash
jupyter notebook raptor_rag.ipynb
```

> **No PDF handy?** `selftest.py` downloads *Attention Is All You Need* automatically, and the notebook falls back to the RAPTOR paper itself.

## 🖥️ The app

| Tab | What you see |
|---|---|
| **1 · Chunk & Preview** | Upload → every leaf chunk in a table → the leaf layer's GMM clusters in UMAP space (bubble size = membership probability) |

<img src="docs/demo-leaves.png" alt="Leaf-layer GMM soft clustering in UMAP space — two clusters with membership-probability bubbles" width="720">

*Tab 1, live: the leaf layer of the Attention paper after UMAP + GMM soft clustering — bubble size = membership probability.*
| **2 · Build & Explore** | Live per-layer build log → interactive tree (hover any node for its full text) → run a query and watch retrieved nodes highlight in red, with a per-level breakdown |
| **3 · Chat** | Streaming answers with the retrieval trace (node levels) appended to every response |

Plus a 🗑 **Reset vector DB** button — Chroma persists to `./chroma_db/` on disk, so wipes are explicit.

## 🎛️ Configuration

Everything lives in `config.py`, and every knob can be overridden from `.env` (see `.env.example`). Run `.venv/bin/python config.py` to see the resolved configuration.

| `.env` variable | Default | What it controls |
|---|---|---|
| `LLM_MODEL` | `google/gemini-3.1-flash-lite` | summarization + Q&A (non-reasoning → fast) |
| `EMBED_MODEL` | `qwen/qwen3-embedding-8b` | embeddings, 4096-dim |
| `RERANK_MODEL` | `qwen/qwen3-reranker-8b` | cross-encoder reranking |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `256` / `50` | leaf chunking (tokens) |
| `MAX_DEPTH` / `MAX_CLUSTERS` | `5` / `10` | tree depth cap / GMM BIC search range |
| `SIMILARITY_TOP_K` | `8` | retrieval top-k |
| `USE_UMAP` | `true` | `false` → PCA fallback (same interface) |
| `COLLECTION_NAME` | `raptor_tree` | Chroma collection |

## 🧠 Models

All models are served through a single [OpenRouter](https://openrouter.ai/) API key:

| Model | Role | Latency |
|---|---|---|
| `google/gemini-3.1-flash-lite` | cluster summarization + answer synthesis | ~2–4s / call |
| `qwen/qwen3-embedding-8b` | embeddings (OpenAI-compatible endpoint) | ~4s / batch |
| `qwen/qwen3-reranker-8b` | retrieval reranking (`/rerank` endpoint) | ~1s / call |

Want quality over speed? `LLM_MODEL=deepseek/deepseek-v4.1-flash-1214` gives stronger summaries at 10–30s each (it's a reasoning model). Benchmark your own candidates with `benchmark_models.py`.

## 📁 Project structure

```
llama-raptor/
├── raptor_rag.ipynb      # 📓 the teaching notebook — every stage explained & visualized
├── raptor_core.py        # ⚙️ shared pipeline engine (mirrors notebook §0–10)
├── app.py                # 🖥️ standalone Gradio app
├── config.py             # 🎛️ all defaults + .env overrides
├── selftest.py           # 🧪 headless end-to-end test (build → retrieve → answer)
├── benchmark_models.py   # ⚖️ benchmark LLMs/rerankers on the real workload
├── requirements.txt
├── .env.example
└── LICENSE
```

## ⚡ Performance

Measured on *Attention Is All You Need* (~50 chunks, 3-layer tree, OpenRouter):

| Stage | Time |
|---|---|
| Tree build (cold) | **~24s** (was 47–52s before parallelization + embedding reuse) |
| Follow-up question (tree already built) | ~5–10s |
| Vector DB size per paper | ~9 MB in `./chroma_db/` |

The bottleneck is API round-trips, not local compute — UMAP/GMM/Chroma together account for under a second (warm).

## 🧪 Testing

```bash
.venv/bin/python selftest.py                    # full pipeline, defaults to the Attention paper
.venv/bin/python selftest.py data/your.pdf      # …or any PDF
.venv/bin/python benchmark_models.py            # compare LLMs & rerankers on the real workload
```

## 🗺️ Roadmap

- [ ] Multi-document trees (forest mode)
- [ ] Async retrieval for the chat tab
- [ ] Export tree as GraphML / JSON
- [ ] Docker one-liner

## 📚 Acknowledgments

- Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*, [arXiv:2401.18059](https://arxiv.org/abs/2401.18059) — the algorithm implemented here.
- The authors' reference implementation (`parthsarthi03/raptor`) — source of the threshold-relaxation and BIC-selection details.
- Built with [LlamaIndex](https://www.llamaindex.ai/), [Chroma](https://www.trychroma.com/), [Gradio](https://gradio.app/) and [OpenRouter](https://openrouter.ai/).

---

<div align="center">
If this helps your teaching or learning, consider giving it a ⭐!
</div>
