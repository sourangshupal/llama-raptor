"""Core RAPTOR pipeline — mirrors raptor_rag.ipynb sections 0–10.

The notebook is the lecture; this module is the engine behind the standalone
Gradio app (app.py). Keep the two in sync when changing the algorithm.

Models (OpenRouter, single API key):
  - deepseek/deepseek-v4.1-flash-1214 : cluster summarization + answer synthesis
  - qwen/qwen3-embedding-8b           : embeddings
  - qwen/qwen3-reranker-8b            : retrieval reranking
"""

import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from llama_index.core import QueryBundle, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openrouter import OpenRouter
from llama_index.readers.file import PDFReader

from config import load_config

# Resolved at import time: DEFAULTS in config.py, overridden by .env entries.
DEFAULT_CONFIG = load_config()

SUMMARY_PROMPT = (
    "You are an expert technical writer. Write a concise, information-dense summary "
    "of the text excerpts below, which all belong to one thematic cluster. Preserve "
    "key entities, definitions, numbers, method names, and claims. Do not preface "
    "the summary with phrases like 'this summary'. Write in well-structured prose. "
    "Limit the summary to at most 250 words.\n\n"
    "TEXTS:\n"
)

QA_TEMPLATE = """Context information from a document is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the question. Cite the ideas you use by referring to the context. If the context does not contain the answer, say so.

Question: {question}
Answer:"""


def setup_models(api_key: str, config: dict) -> None:
    Settings.llm = OpenRouter(
        model=config["llm_model"], api_key=api_key, max_tokens=4096
    )
    Settings.embed_model = OpenAIEmbedding(
        # llama-index validates `model` against OpenAI's enum; `model_name`
        # overrides the engine id actually sent to the API (OpenRouter sees this).
        model="text-embedding-3-small",
        model_name=config["embed_model"],
        api_key=api_key,
        api_base=config["base"],
        embed_batch_size=32,
    )


class EmptyLLMResponse(Exception):
    """The reasoning model occasionally returns reasoning but empty content."""


@retry(stop=stop_after_attempt(8), wait=wait_exponential(min=1, max=10))
def _complete(prompt: str) -> str:
    text = Settings.llm.complete(prompt).text.strip()
    if not text:
        raise EmptyLLMResponse()
    return text


def call_llm(prompt: str) -> str:
    try:
        return _complete(prompt)
    except Exception:
        raise RuntimeError(
            "LLM returned empty responses 8 times in a row — the model/provider "
            "is flaky right now. Try again in a minute."
        )


# ── embeddings ────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    out = []
    bs = Settings.embed_model.embed_batch_size
    for i in range(0, len(texts), bs):
        out.extend(Settings.embed_model.get_text_embedding_batch(texts[i:i + bs]))
    return np.asarray(out, dtype=np.float32)


def embed_query(q: str) -> np.ndarray:
    return np.asarray(Settings.embed_model.get_query_embedding(q), dtype=np.float32)


# ── clustering engine (RAPTOR paper: UMAP → GMM w/ BIC → soft assignment) ─────

def reduce_dims(emb: np.ndarray, config: dict) -> np.ndarray:
    n = len(emb)
    # UMAP needs enough points to build a neighbourhood graph; tiny layers
    # (the 2–3 parent summaries near the root) go straight to PCA.
    if n <= 3 or not config["use_umap"]:
        from sklearn.decomposition import PCA
        return PCA(n_components=min(2, n - 1),
                   random_state=config["random_state"]).fit_transform(emb)
    import umap
    return umap.UMAP(
        n_neighbors=max(2, min(15, n - 1)), n_components=2,
        metric="cosine", random_state=config["random_state"],
        compatibility_layout=True,
    ).fit_transform(emb)


def fit_gmm_bic(reduced: np.ndarray, config: dict):
    from sklearn.mixture import GaussianMixture
    n = len(reduced)
    # BIC tends to pick k=1 on classroom-scale layers (tens of nodes); the paper
    # builds trees over hundreds. Floor k at 2 for layers with >= 8 nodes so the
    # tree actually branches — a documented, deliberate deviation from the paper.
    k_min = 2 if n >= 8 else 1
    best, best_bic = None, np.inf
    for k in range(k_min, min(config["max_clusters"], n - 1) + 1):
        g = GaussianMixture(n_components=k, covariance_type="full",
                            random_state=config["random_state"]).fit(reduced)
        if g.bic(reduced) < best_bic:
            best, best_bic = g, g.bic(reduced)
    return best


def cluster_nodes(nodes: list[TextNode], config: dict, threshold: float | None = None):
    """One RAPTOR clustering round. Returns (clusters, outliers, debug)."""
    threshold = config["gmm_threshold"] if threshold is None else threshold
    emb = embed_texts([n.text for n in nodes])
    reduced = reduce_dims(emb, config)
    gmm = fit_gmm_bic(reduced, config)

    # Relax the threshold until ~80% of points are assigned (authors' approach,
    # tightened: on small layers the paper's 50% target leaves a degenerate tree)
    while threshold > 0:
        probs = gmm.predict_proba(reduced)
        assigned = {i for i, p in enumerate(probs) if p.max() >= threshold}
        if len(assigned) >= max(2, int(0.8 * len(nodes))):
            break
        threshold -= config["threshold_step"]

    probs = gmm.predict_proba(reduced)
    clusters, outliers = defaultdict(list), []
    for i, p in enumerate(probs):
        j = int(p.argmax())
        if p[j] >= threshold and sum(probs[:, j] >= threshold) > 1:
            clusters[j].append(nodes[i])
        else:
            outliers.append(nodes[i])

    debug = dict(reduced=reduced, probs=probs, threshold=threshold,
                 k=gmm.n_components, outliers={id(o) for o in outliers},
                 emb=emb)
    return list(clusters.values()), outliers, debug


# ── recursive tree construction ───────────────────────────────────────────────

def summarize_cluster(nodes: list[TextNode]) -> str:
    joined = "\n---\n".join(f"[excerpt {i + 1}]\n{n.text}" for i, n in enumerate(nodes))
    try:
        return call_llm(SUMMARY_PROMPT + joined)
    except RuntimeError:
        # classroom fallback: never let a flaky provider kill the whole tree build
        import warnings
        warnings.warn("summarization failed after retries — using raw excerpt text for this node")
        return " ".join(n.text for n in nodes)[:1500]


def build_tree(leaves: list[TextNode], config: dict, on_layer=None,
               max_workers: int = 4):
    """Bottom-up RAPTOR construction.

    on_layer(level, n_summaries, cluster_sizes, n_outliers, elapsed) is called
    after every layer — used for CLI logs and Gradio progress bars.
    Returns (registry, top_layer, emb_index): the emb_index maps every node id
    to its embedding so persistence never has to re-embed.
    """
    registry = {n.id_: n for n in leaves}
    layer, level = leaves, 0
    emb_index: dict[str, np.ndarray] = {}
    while len(layer) > 1 and level < config["max_depth"]:
        t0 = time.time()
        clusters, outliers, dbg = cluster_nodes(layer, config)
        emb_index.update({n.id_: e for n, e in zip(layer, dbg["emb"])})

        # Summarize all clusters in parallel — the calls are independent,
        # and the reasoning model is the slowest step by far.
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            summaries = list(pool.map(summarize_cluster, clusters))

        next_layer = []
        for c, summary_text in zip(clusters, summaries):
            parent = TextNode(
                text=summary_text,
                metadata={
                    "level": level + 1,
                    "node_type": "summary",
                    "parent_id": None,
                    "children_ids": json.dumps([n.id_ for n in c]),
                },
            )
            for child in c:
                child.metadata["parent_id"] = parent.id_
            registry[parent.id_] = parent
            next_layer.append(parent)

        # guard: clustering made no progress → carry everything up unchanged
        if len(next_layer) + len(outliers) >= len(layer):
            outliers, next_layer = layer, []

        layer = next_layer + outliers
        level += 1
        if on_layer:
            sizes = [len(json.loads(registry[n.id_].metadata["children_ids"]))
                     for n in next_layer]
            on_layer(level, len(next_layer), sizes, len(outliers), time.time() - t0)
    return registry, layer, emb_index


# ── visualization ─────────────────────────────────────────────────────────────

PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2",
           "#eeca3b", "#b279a2", "#ff9da6", "#9d755d", "#bab0ac"]


def render_tree_html(registry: dict[str, TextNode], highlight_ids=None,
                     height: str = "600px") -> str:
    """Interactive pyvis tree; highlight_ids tints retrieved nodes red."""
    from pyvis.network import Network
    net = Network(height=height, width="100%", directed=True,
                  notebook=False, cdn_resources="in_line", bgcolor="#ffffff")
    hi = set(highlight_ids or [])
    for nid, n in registry.items():
        lvl = int(n.metadata["level"])
        net.add_node(
            nid, label=f"L{lvl} · {nid[:4]}",
            title=f"<b>level {lvl} · {n.metadata['node_type']}</b><br><br>"
                  + n.text.replace("<", "&lt;")[:800],
            color="#ff4b4b" if nid in hi else PALETTE[lvl % len(PALETTE)],
            shape="box", font={"size": 11},
        )
    for nid, n in registry.items():
        for c in json.loads(n.metadata["children_ids"]):
            if c in registry:
                net.add_edge(nid, c)
    return net.generate_html()


# ── reranker (OpenRouter /rerank; no off-the-shelf llama-index package exists) ─

class OpenRouterRerank(BaseNodePostprocessor):
    model: str = DEFAULT_CONFIG["rerank_model"]
    top_n: int = DEFAULT_CONFIG["rerank_top_n"]
    api_key: str = ""
    base: str = DEFAULT_CONFIG["base"]

    def _postprocess_nodes(self, nodes, query_bundle=None, **kwargs):
        if not nodes:
            return []
        query_str = query_bundle.query_str if query_bundle else ""
        resp = httpx.post(
            f"{self.base}/rerank",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "HTTP-Referer": "https://openrouter.ai/",
                     "X-Title": "raptor-teaching-app"},
            json={"model": self.model, "query": query_str,
                  "documents": [n.get_content() for n in nodes]},
            timeout=90,
        )
        resp.raise_for_status()
        results = sorted(resp.json()["results"], key=lambda r: -r["relevance_score"])
        return [NodeWithScore(node=nodes[r["index"]].node, score=r["relevance_score"])
                for r in results][: self.top_n]


# ── the pipeline object used by app.py and the CLI tests ─────────────────────

class RaptorTree:
    """Full RAPTOR pipeline over one PDF: chunks → tree → Chroma → retrieve → answer."""

    def __init__(self, api_key: str, config: dict | None = None):
        self.config = config or load_config()
        setup_models(api_key, self.config)
        self.reranker = OpenRouterRerank(
            model=self.config["rerank_model"],
            top_n=self.config["rerank_top_n"],
            api_key=api_key,
            base=self.config["base"],
        )
        self.splitter = SentenceSplitter(
            chunk_size=self.config["chunk_size"],
            chunk_overlap=self.config["chunk_overlap"],
        )
        self.registry: dict[str, TextNode] = {}
        self.leaf_nodes: list[TextNode] = []
        self.top_layer: list[TextNode] = []
        self.EMB: dict[str, np.ndarray] = {}
        self._collection = None
        self.build_log: list[str] = []

    # ── ingestion & chunking ──
    def load_pdf_text(self, pdf_path: str | Path) -> str:
        docs = PDFReader().load_data(file=pdf_path)
        return "\n\n".join(d.get_content() for d in docs)

    def make_leaf_nodes(self, text: str) -> list[TextNode]:
        return [
            TextNode(text=t, metadata={"level": 0, "node_type": "leaf",
                                       "parent_id": None, "children_ids": "[]"})
            for t in self.splitter.split_text(text)
        ]

    def chunks_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "chunk": range(len(self.leaf_nodes)),
            "chars": [len(n.text) for n in self.leaf_nodes],
            "preview": [n.text[:110].replace("\n", " ") + "…" for n in self.leaf_nodes],
        })

    def leaf_cluster_html(self) -> str:
        """UMAP scatter of the leaf layer coloured by first-round GMM cluster."""
        import plotly.express as px
        clusters, outliers, dbg = cluster_nodes(self.leaf_nodes, self.config)
        labels = []
        for n in self.leaf_nodes:
            labels.append(next((ci for ci, c in enumerate(clusters)
                                if any(id(x) == id(n) for x in c)), "outlier"))
        df = pd.DataFrame({
            "UMAP-1": dbg["reduced"][:, 0], "UMAP-2": dbg["reduced"][:, 1],
            "cluster": labels, "membership": dbg["probs"].max(axis=1).round(2),
            "preview": [n.text[:80] for n in self.leaf_nodes],
        })
        fig = px.scatter(df, x="UMAP-1", y="UMAP-2", color="cluster",
                         size="membership",
                         title=f"Leaf layer — GMM(k={dbg['k']}) soft clustering "
                               f"(bubble = membership probability)")
        return fig.to_html(full_html=False, include_plotlyjs="cdn")

    # ── build & persist ──
    def build(self, pdf_path: str | Path, on_layer=None) -> None:
        text = self.load_pdf_text(pdf_path)
        self.leaf_nodes = self.make_leaf_nodes(text)
        self.build_log = []
        cb = on_layer or (lambda lvl, n, sizes, n_out, dt: self.build_log.append(
            f"L{lvl}: {n} summaries from clusters {sizes} + {n_out} carried-up "
            f"nodes ({dt:.0f}s)"))
        self.registry, self.top_layer, self.EMB = build_tree(
            self.leaf_nodes, self.config, cb)
        self.persist()

    def persist(self) -> None:
        import chromadb
        client = chromadb.PersistentClient(path=self.config["chroma_dir"])
        existing = {getattr(c, "name", c) for c in client.list_collections()}
        if self.config["collection_name"] in existing:
            client.delete_collection(self.config["collection_name"])
        self._collection = client.get_or_create_collection(
            self.config["collection_name"], metadata={"hnsw:space": "cosine"})
        ids = list(self.registry.keys())
        # Reuse embeddings collected during clustering; only new summary nodes
        # (added after their layer was embedded) need a fresh call.
        missing = [i for i in ids if i not in self.EMB]
        if missing:
            embs = embed_texts([self.registry[i].text for i in missing])
            for i, e in zip(missing, embs):
                self.EMB[i] = e
        for s in range(0, len(ids), 64):
            chunk = ids[s:s + 64]
            self._collection.upsert(
                ids=chunk,
                documents=[self.registry[i].text for i in chunk],
                embeddings=[self.EMB[i].tolist() for i in chunk],
                metadatas=[{
                    "level": int(self.registry[i].metadata["level"]),
                    "node_type": self.registry[i].metadata["node_type"],
                    "parent_id": self.registry[i].metadata.get("parent_id") or "",
                    "children_ids": self.registry[i].metadata["children_ids"],
                } for i in chunk],
            )

    # ── retrieval ──
    def _levels(self) -> list[int]:
        return sorted({n.metadata["level"] for n in self.registry.values()},
                      reverse=True)

    def retrieve_collapsed(self, query, top_k=None, use_rerank=True):
        top_k = top_k or self.config["similarity_top_k"]
        qe = embed_query(query)
        res = self._collection.query(
            query_embeddings=[qe.tolist()],
            n_results=top_k * self.config["collapsed_fetch_mult"])
        nodes = [NodeWithScore(node=self.registry[i], score=1.0 - d)
                 for i, d in zip(res["ids"][0], res["distances"][0])
                 if i in self.registry]
        if use_rerank:
            nodes = self.reranker.postprocess_nodes(nodes, QueryBundle(query_str=query))[:top_k]
        return nodes

    def retrieve_tree_traversal(self, query, top_k=None, use_rerank=True):
        from sklearn.metrics.pairwise import cosine_similarity
        top_k = top_k or self.config["similarity_top_k"]
        qemb = embed_query(query).reshape(1, -1)
        levels = self._levels()
        current = [i for i, n in self.registry.items()
                   if n.metadata["level"] == levels[0]]
        selected: list[NodeWithScore] = []
        for li, _lvl in enumerate(levels):
            cand = [i for i in current if i in self.registry]
            if not cand:
                break
            sims = cosine_similarity(qemb, np.stack([self.EMB[i] for i in cand])).ravel()
            top = np.argsort(-sims)[:top_k]
            layer_sel = [NodeWithScore(node=self.registry[cand[j]], score=float(sims[j]))
                         for j in top]
            if use_rerank and len(layer_sel) > 1:
                layer_sel = self.reranker.postprocess_nodes(layer_sel, QueryBundle(query_str=query))
            selected.extend(layer_sel)
            if li == len(levels) - 1:
                break
            child_level = levels[li + 1]
            nxt = [c for nws in layer_sel
                   for c in json.loads(nws.node.metadata["children_ids"])
                   if c in self.registry
                   and self.registry[c].metadata["level"] == child_level]
            current = list(dict.fromkeys(nxt))
        return selected

    def retrieve_flat(self, query, top_k=None):
        """Classic-RAG baseline: leaves only."""
        top_k = top_k or self.config["similarity_top_k"]
        qe = embed_query(query)
        res = self._collection.query(query_embeddings=[qe.tolist()],
                                     n_results=top_k, where={"node_type": "leaf"})
        return [NodeWithScore(node=self.registry[i], score=1.0 - d)
                for i, d in zip(res["ids"][0], res["distances"][0])
                if i in self.registry]

    def retrieve(self, query, mode="collapsed", top_k=None, use_rerank=True):
        return {"collapsed": self.retrieve_collapsed,
                "tree_traversal": self.retrieve_tree_traversal}[mode](
            query, top_k=top_k, use_rerank=use_rerank)

    # ── answering ──
    def answer(self, query, mode="collapsed", top_k=None, use_rerank=True):
        nodes = self.retrieve(query, mode=mode, top_k=top_k, use_rerank=use_rerank)
        context = "\n\n".join(
            f"[node {n.node.id_[:6]} · level {n.node.metadata['level']} · "
            f"{n.node.metadata['node_type']}]\n{n.node.text}" for n in nodes)
        prompt = QA_TEMPLATE.format(context=context, question=query)
        return Settings.llm.stream_complete(prompt), nodes

    # ── stats & visualization ──
    def level_dist(self, nodes) -> str:
        s = pd.Series([n.node.metadata["level"] for n in nodes]).value_counts().sort_index()
        return " · ".join(f"L{l}: {c}" for l, c in s.items())

    def tree_html(self, highlight_ids=None, height="600px") -> str:
        return render_tree_html(self.registry, highlight_ids, height)

    def stats_md(self, pdf_name: str) -> str:
        n_leaf = sum(1 for n in self.registry.values() if n.metadata["node_type"] == "leaf")
        n_sum = len(self.registry) - n_leaf
        levels = sorted({n.metadata["level"] for n in self.registry.values()})
        log = "\n".join(f"    {line}" for line in self.build_log)
        return (f"## ✅ Tree built from `{pdf_name}`\n\n"
                f"**{len(self.registry)} nodes** ({n_leaf} leaves, {n_sum} summaries) "
                f"· levels {levels}\n\n```\n{log}\n```")
