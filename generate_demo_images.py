"""Regenerate the README demo images (docs/demo-tree.png, docs/demo-leaves.png).

Builds the tree from data/attention.pdf, renders the interactive pyvis tree and
the leaf-layer GMM scatter as standalone HTML, and screenshots them with
headless Chrome. Run:  .venv/bin/python generate_demo_images.py
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent)

from dotenv import load_dotenv

load_dotenv("./.env")

from raptor_core import RaptorTree

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PDF = "data/attention.pdf"

Path("docs").mkdir(exist_ok=True)

print("building tree (this makes live API calls, ~30s)…")
tree = RaptorTree(api_key=os.environ["OPENROUTER_API_KEY"])
tree.build(PDF)

# 1) full tree, with a retrieval highlight so the demo shows the feature
q = "Explain the overall architecture of the Transformer and how its encoder and decoder differ."
highlight = [n.node.id_ for n in tree.retrieve_tree_traversal(q)]
Path("docs/demo-tree.html").write_text(tree.tree_html(highlight_ids=highlight, height="900px"))

# 2) leaf-layer GMM clustering scatter
Path("docs/demo-leaves.html").write_text(tree.leaf_cluster_html())

for name in ("demo-tree", "demo-leaves"):
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
         "--force-device-scale-factor=2", "--window-size=1500,950",
         "--virtual-time-budget=20000",
         f"--screenshot=docs/{name}.png",
         f"file://{Path('docs/' + name + '.html').resolve()}"],
        check=True, capture_output=True, timeout=120)
    print(f"docs/{name}.png", Path(f"docs/{name}.png").stat().st_size, "bytes")
print("done")
