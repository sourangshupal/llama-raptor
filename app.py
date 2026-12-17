"""Standalone RAPTOR Tree RAG app — no Jupyter required.

Run:  .venv/bin/python app.py           (opens http://127.0.0.1:7860)

Everything is staged and visible, top to bottom:
  Tab 1 · Chunk & Preview  — upload a PDF, see every leaf chunk, then watch the
                             GMM clustering of the leaf layer in UMAP space.
  Tab 2 · Build & Explore  — recursive cluster→summarize layers with a live log,
                             the interactive tree (pyvis), and retrieval that
                             highlights exactly which nodes fed the results.
  Tab 3 · Chat             — conversational Q&A over the tree, with the retrieval
                             trace appended to every answer.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv("./.env")
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    raise SystemExit("OPENROUTER_API_KEY not set — copy .env.example to .env and add your key.")

import gradio as gr

from raptor_core import RaptorTree

tree = RaptorTree(api_key=API_KEY)
_tmp_pdf: str | None = None   # staged uploaded file awaiting tree build


# ── Tab 1 · chunking preview ─────────────────────────────────────────────────

def analyze_chunks(pdf_file, progress=gr.Progress()):
    """Stage 1: parse → split → show chunks + leaf-layer GMM clustering."""
    global tree, _tmp_pdf
    if pdf_file is None:
        return None, "<p>Upload a PDF first.</p>", ""
    progress(0.2, desc="Reading PDF…")
    _tmp_pdf = pdf_file.name
    name = Path(pdf_file.name).name
    text = tree.load_pdf_text(pdf_file.name)
    progress(0.4, desc=f"Splitting into leaf chunks ({tree.config['chunk_size']} tokens)…")
    tree.leaf_nodes = tree.make_leaf_nodes(text)
    progress(0.6, desc="Embedding leaves & fitting GMM (qwen3-embedding-8b)…")
    scatter_html = tree.leaf_cluster_html()
    progress(1.0, desc="Done")
    info = (f"**{name}** — {len(text):,} characters → **{len(tree.leaf_nodes)} leaf chunks** "
            f"(level 0). Bubble colour = GMM cluster, size = membership probability. "
            f"Now build the tree ↓")
    return tree.chunks_df(), scatter_html, info


def reset_db():
    """Wipe every collection from the on-disk Chroma DB and clear in-memory state."""
    import shutil
    shutil.rmtree(tree.config["chroma_dir"], ignore_errors=True)
    tree.registry, tree.EMB, tree.leaf_nodes, tree.top_layer = {}, {}, [], []
    tree._collection = None
    return (f"✅ Vector DB wiped (`{tree.config['chroma_dir']}/` deleted). "
            "Upload a PDF and analyze chunks to start fresh.")


def build_tree_ui(progress=gr.Progress()):
    """Stage 2: recursive cluster → summarize → parent, layer by layer."""
    global tree
    if not tree.leaf_nodes or not _tmp_pdf:
        return "<p>Run 'Analyze chunks' first.</p>", "", ""
    log_lines: list[str] = []

    def on_layer(lvl, n, sizes, out, dt):
        line = f"L{lvl}: {n} summaries from clusters {sizes} + {out} carried-up ({dt:.0f}s)"
        log_lines.append(line)
        progress(0.1 + 0.85 * lvl / 6, desc=line)

    progress(0.05, desc="Building RAPTOR tree (deepseek-v4.1-flash summarization)…")
    tree.build(_tmp_pdf, on_layer=on_layer)
    progress(1.0, desc="Done")
    return (tree.stats_md(Path(_tmp_pdf).name),
            tree.tree_html(),
            f"*{len(tree.registry)} nodes persisted to Chroma — go explore →*")


# ── Tab 2 · retrieval exploration ────────────────────────────────────────────

def explore(query, mode, top_k, use_rerank):
    if not tree.registry:
        return "Build the tree first (Build tab).", ""
    got = tree.retrieve(query, mode=mode, top_k=int(top_k), use_rerank=use_rerank)
    lines = [f"**{len(got)} nodes retrieved** — {tree.level_dist(got)}", ""]
    for r, n in enumerate(got, 1):
        lines.append(f"{r}. `L{n.node.metadata['level']}` ({n.score:.3f}) "
                     f"{n.node.text[:110].replace(chr(10), ' ')}…")
    return "\n".join(lines), tree.tree_html(highlight_ids=[n.node.id_ for n in got])


# ── Tab 3 · chat ─────────────────────────────────────────────────────────────

def respond(message, history, mode, top_k, use_rerank):
    if not tree.registry:
        yield "Build the tree first (Build tab)."
        return
    stream, used = tree.answer(message, mode=mode, top_k=int(top_k),
                               use_rerank=use_rerank)
    acc = ""
    for tok in stream:
        acc += tok.delta
        yield acc
    yield acc + f"\n\n---\n_📍 retrieved {len(used)} nodes · {tree.level_dist(used)}_"


# ── UI ───────────────────────────────────────────────────────────────────────

mode_in = gr.Radio(["tree_traversal", "collapsed"], value="tree_traversal",
                   label="Retrieval mode")
k_in = gr.Slider(2, 20, value=tree.config["similarity_top_k"], step=1,
                 label="top-k")
rr_in = gr.Checkbox(value=True, label="Rerank with qwen3-reranker-8b")

with gr.Blocks(title="RAPTOR Tree RAG") as demo:
    gr.Markdown("# 🌳 RAPTOR Tree RAG\n"
                "Recursive Abstractive Processing for Tree-Organized Retrieval — "
                "every stage visible: chunks → clustering → summary tree → retrieval.")
    with gr.Tab("1 · Chunk & Preview"):
        with gr.Row():
            file_in = gr.File(label="Upload a PDF", file_types=[".pdf"])
            chunk_btn = gr.Button("Analyze chunks", variant="primary")
        chunks_md = gr.Markdown()
        chunks_tbl = gr.DataFrame(label="Leaf chunks (level 0)", interactive=False)
        leaf_plot = gr.HTML()
        chunk_btn.click(analyze_chunks, file_in,
                        [chunks_tbl, leaf_plot, chunks_md])
        gr.Markdown("---")
        reset_btn = gr.Button("🗑 Reset vector DB (wipe chroma_db/)",
                              variant="stop")
        reset_md = gr.Markdown()
        reset_btn.click(reset_db, None, reset_md)
    with gr.Tab("2 · Build & Explore"):
        build_btn = gr.Button("Build RAPTOR tree", variant="primary")
        build_md = gr.Markdown()
        build_html = gr.HTML()
        build_btn.click(build_tree_ui, None, [build_md, build_html, chunks_md])
        gr.Markdown("---\n### Retrieval explorer — retrieved nodes highlight in red on the tree")
        with gr.Row():
            q_in = gr.Textbox(label="Query", placeholder="Ask something thematic…",
                              scale=3)
            go_btn = gr.Button("Run retrieval", variant="primary")
        with gr.Row():
            e_mode, e_k, e_rr = mode_in, k_in, rr_in
        expl_md = gr.Markdown()
        expl_html = gr.HTML()
        go_btn.click(explore, [q_in, e_mode, e_k, e_rr], [expl_md, expl_html])
    with gr.Tab("3 · Chat"):
        with gr.Row():
            c_mode, c_k, c_rr = mode_in, k_in, rr_in
        gr.ChatInterface(respond, additional_inputs=[c_mode, c_k, c_rr])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", show_error=True)
