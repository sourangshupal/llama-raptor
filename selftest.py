"""Headless end-to-end self-test of the RAPTOR pipeline.

Usage:  .venv/bin/python selftest.py [pdf_path]

Defaults to data/attention.pdf (downloads it if missing). Exercises every stage:
build (chunk -> cluster -> summarize -> persist), integrity checks, both
retrieval modes vs the flat baseline, the reranker, and answer streaming.
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent)

from dotenv import load_dotenv

load_dotenv("./.env")

from raptor_core import RaptorTree

pdf = sys.argv[1] if len(sys.argv) > 1 else "data/attention.pdf"
if not Path(pdf).exists():
    Path("data").mkdir(exist_ok=True)
    print(f"downloading {pdf} …")
    urllib.request.urlretrieve("https://arxiv.org/pdf/1706.03762", pdf)

t0 = time.time()
tree = RaptorTree(api_key=os.environ["OPENROUTER_API_KEY"])

print("=" * 70)
print(f"BUILD: {Path(pdf).name}")
print("=" * 70)
tree.build(pdf, on_layer=lambda lvl, n, sizes, out, dt:
           print(f"  layer {lvl}: {n} summaries from clusters {sizes} "
                 f"+ {out} carried-up ({dt:.0f}s)"))
print(f"\n{len(tree.leaf_nodes)} leaves -> {len(tree.registry)} nodes, "
      f"levels {tree._levels()}, build {time.time() - t0:.0f}s")

problems = []
for nid, n in tree.registry.items():
    for c in json.loads(n.metadata["children_ids"]):
        if c not in tree.registry:
            problems.append(f"{nid[:8]} dangling child")
        elif tree.registry[c].metadata.get("parent_id") != nid:
            problems.append(f"{nid[:8]} child does not point back")
assert not problems, problems[:5]
print("integrity: child<->parent links symmetric OK")

roots = [n for n in tree.registry.values() if not n.metadata.get("parent_id")]
print(f"\nroot summary (level {roots[0].metadata['level']}):")
print("  " + roots[0].text[:350].replace("\n", " ") + "…")

print("\n" + "=" * 70)
print("RETRIEVAL: factoid vs thematic")
print("=" * 70)
qs = [
    ("factoid", "How many attention heads does the base Transformer use, and what is the dimension of each head?"),
    ("thematic", "Explain the overall architecture of the Transformer and how its encoder and decoder differ."),
]
for kind, q in qs:
    print(f"\n── {kind}: {q[:70]}…")
    for mode in ("collapsed", "tree_traversal"):
        got = tree.retrieve(q, mode=mode)
        print(f"  {mode:15s}: {len(got)} nodes [{tree.level_dist(got)}]")
    flat = tree.retrieve_flat(q)
    print(f"  {'flat baseline':15s}: {len(flat)} nodes [{tree.level_dist(flat)}]")

print("\n" + "=" * 70)
print("RERANKER before/after (collapsed, thematic query)")
print("=" * 70)
q = qs[1][1]
for tag, nodes in (("embedding-only", tree.retrieve_collapsed(q, use_rerank=False)),
                   ("after rerank", tree.retrieve_collapsed(q, use_rerank=True))):
    print(f"  {tag}:")
    for r, n in enumerate(nodes[:4], 1):
        print(f"    {r}. L{n.node.metadata['level']} ({n.score:.3f}) "
              f"{n.node.text[:70].replace(chr(10), ' ')}…")

print("\n" + "=" * 70)
print("ANSWER (tree_traversal)")
print("=" * 70)
stream, used = tree.answer(qs[1][1], mode="tree_traversal")
print(f"(nodes used: {tree.level_dist(used)})\n")
acc = ""
for tok in stream:
    acc += tok.delta
print(acc[:900])
print(f"\nTOTAL: {time.time() - t0:.0f}s — ALL SYSTEMS OK")
