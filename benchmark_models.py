"""Benchmark fast non-reasoning LLMs + rerankers on the REAL RAPTOR workload."""
import os, sys, time, httpx
sys.path.insert(0, "/Users/sourangshupal/Downloads/llama-raptor")
os.chdir("/Users/sourangshupal/Downloads/llama-raptor")
from dotenv import load_dotenv
load_dotenv("./.env")
KEY = os.environ["OPENROUTER_API_KEY"]

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from raptor_core import SUMMARY_PROMPT

text = "\n\n".join(d.get_content() for d in PDFReader().load_data(file="data/attention.pdf"))
chunks = SentenceSplitter(chunk_size=256, chunk_overlap=50).split_text(text)
SUMMARY_INPUT = SUMMARY_PROMPT + "\n---\n".join(f"[excerpt {i+1}]\n{c}" for i, c in enumerate(chunks[:32]))
QUERY = "Explain the overall architecture of the Transformer and how its encoder and decoder differ."
DOCS = chunks[:16]

LLM_CANDIDATES = [
    "deepseek/deepseek-v4.1-flash-1214",   # current (reasoning) — baseline
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash",
    "qwen/qwen3-30b-a3b",
    "deepseek/deepseek-v3.2",
    "mistralai/ministral-8b-2512",
]
RERANK_CANDIDATES = [
    "qwen/qwen3-reranker-8b",   # current — baseline
    "qwen/qwen3-reranker-4b",
    "baai/bge-reranker-v2-m3",
]

print("=" * 78)
print("LLM BENCHMARK — real summarization prompt (32 excerpts, max_tokens=1024)")
print("=" * 78)
for model in LLM_CANDIDATES:
    t0 = time.perf_counter()
    try:
        r = httpx.post("https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {KEY}"},
            json={"model": model,
                  "messages": [{"role": "user", "content": SUMMARY_INPUT}],
                  "max_tokens": 1024},
            timeout=180)
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            print(f"{model:42s} HTTP {r.status_code}: {str(r.json())[:120]}")
            continue
        ch = r.json()["choices"][0]
        content = ch["message"].get("content") or ""
        print(f"{model:42s} {dt:6.1f}s  {len(content):5d} chars  finish={ch.get('finish_reason')}")
        print(f"    head: {content[:130].replace(chr(10), ' ')}")
    except Exception as e:
        print(f"{model:42s} FAILED: {type(e).__name__} {str(e)[:100]}")

print()
print("=" * 78)
print("RERANKER BENCHMARK — real query + 16 chunks")
print("=" * 78)
for model in RERANK_CANDIDATES:
    t0 = time.perf_counter()
    try:
        r = httpx.post("https://openrouter.ai/api/v1/rerank",
            headers={"Authorization": f"Bearer {KEY}"},
            json={"model": model, "query": QUERY, "documents": DOCS},
            timeout=120)
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            print(f"{model:42s} HTTP {r.status_code}: {str(r.json())[:120]}")
            continue
        n = len(r.json().get("results", []))
        top = r.json()["results"][0]["relevance_score"]
        print(f"{model:42s} {dt:6.1f}s  {n} results scored, top={top:.3f}")
    except Exception as e:
        print(f"{model:42s} FAILED: {type(e).__name__} {str(e)[:100]}")
