"""
Reproducible Retrieval Benchmark (Phase 2.2)

Evaluates and compares four retrieval configurations across labeled bug-fix queries:
1. BM25-only (SimpleBM25Index)
2. Dense FAISS-only (FAISS IndexFlatL2)
3. Hybrid RRF (BM25 + FAISS, k=60)
4. Hybrid RRF + QueryRewriter (triggered when RetrievalEvaluator returns INSUFFICIENT)

Outputs Recall@5, MRR@5, and P95 retrieval latency (ms) to
benchmarks/results/retrieval_metrics.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.indexer.ast_chunker import chunk_file
from backend.indexer.models import CodeChunk
from backend.indexer.retriever import HybridRetriever, SimpleBM25Index, tokenize_code
from backend.indexer.scanner import scan_repository
from backend.rag.evaluator import QueryRewriter, RetrievalEvaluator


class LocalHashedDenseEmbeddings(Embeddings):
    """
    Deterministic offline dense embeddings (L2-normalized hashed token + char-3gram
    projections into 384 dimensions) backed by real FAISS IndexFlatL2 similarity search.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_code(text)
        # Word + symbol tokens
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 1.5
        # Character 3-grams over normalized text for morphological similarity
        norm = " ".join(tokens)
        for i in range(max(0, len(norm) - 2)):
            gram = norm[i : i + 3]
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 0.35

        norm_l2 = float(np.linalg.norm(vec))
        if norm_l2 > 0:
            vec /= norm_l2
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def _load_repo_index(repo_dir: Path, embeddings: Embeddings) -> Tuple[List[CodeChunk], SimpleBM25Index, FAISS]:
    scanned = scan_repository(str(repo_dir))
    chunks: List[CodeChunk] = []
    docs: List[Document] = []
    for sf in scanned:
        if not sf.relative_path.endswith(".py"):
            continue
        file_chunks = chunk_file(sf.absolute_path, sf.relative_path)
        for ch in file_chunks:
            chunks.append(ch)
            docs.append(
                Document(
                    page_content=ch.content,
                    metadata={
                        "file": ch.file_path,
                        "source": ch.file_path,
                        "symbol": ch.symbol_name,
                        "line_start": ch.start_line,
                        "line_end": ch.end_line,
                        "symbol_type": ch.symbol_type or ch.chunk_type,
                        "source_hash": ch.source_hash,
                    },
                )
            )
    bm25 = SimpleBM25Index(chunks)
    faiss_store = FAISS.from_documents(docs, embeddings)
    return chunks, bm25, faiss_store


def _doc_to_chunk(doc: Document) -> CodeChunk:
    meta = doc.metadata or {}
    return CodeChunk(
        file_path=meta.get("file") or meta.get("source", "unknown"),
        chunk_type=meta.get("symbol_type") or "dense",
        symbol_name=meta.get("symbol"),
        content=doc.page_content,
        start_line=meta.get("line_start", 1),
        end_line=meta.get("line_end", 1),
        docstring=None,
        decorators=[],
        symbol_type=meta.get("symbol_type"),
        source_hash=meta.get("source_hash"),
    )


def _match_rank(chunks: List[CodeChunk], expected_files: List[str], top_k: int = 5) -> Tuple[float, float]:
    """Returns (hit@k, reciprocal_rank@k) checking unique ranked files in order."""
    seen_files: List[str] = []
    for ch in chunks:
        fp = ch.file_path.replace("\\", "/")
        if fp not in seen_files:
            seen_files.append(fp)
        if len(seen_files) >= top_k:
            break

    expected_norm = {f.replace("\\", "/") for f in expected_files}
    for idx, fp in enumerate(seen_files, start=1):
        if fp in expected_norm or any(fp.endswith(f"/{ef}") or fp == ef for ef in expected_norm):
            return 1.0, 1.0 / idx
    return 0.0, 0.0


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 3)


def run_benchmark(embeddings_mode: str = "auto") -> Dict:
    dataset_path = REPO_ROOT / "benchmarks" / "datasets" / "retrieval_queries.json"
    queries = json.loads(dataset_path.read_text(encoding="utf-8"))

    embedding_backend_name = "local-hashed-dense-384d"
    embeddings: Embeddings = LocalHashedDenseEmbeddings(dim=384)
    if embeddings_mode == "nvidia" or (embeddings_mode == "auto" and os.getenv("NVIDIA_API_KEY")):
        if embeddings_mode == "nvidia":
            from backend.rag.indexer import get_embeddings
            embeddings = get_embeddings()
            embedding_backend_name = "nvidia/nv-embedqa-e5-v5"

    repo_cache: Dict[str, Tuple[List[CodeChunk], SimpleBM25Index, FAISS]] = {}
    hybrid = HybridRetriever()

    modes = ["bm25_only", "faiss_only", "hybrid_rrf", "hybrid_rrf_rewriter"]
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"hits": [], "mrrs": [], "latencies_ms": []} for m in modes
    }
    rewrite_triggered = 0

    for item in queries:
        repo_rel = item["repo_root"]
        if repo_rel not in repo_cache:
            repo_cache[repo_rel] = _load_repo_index(REPO_ROOT / repo_rel, embeddings)
        _chunks, bm25, faiss_store = repo_cache[repo_rel]
        query = item["query"]
        expected_files = item["expected_files"]

        # 1. BM25-only
        t0 = time.perf_counter()
        sparse_top = [c for c, _ in bm25.search(query, top_n=20)]
        t_bm25 = (time.perf_counter() - t0) * 1000.0
        h, rr = _match_rank(sparse_top, expected_files, top_k=5)
        stats["bm25_only"]["hits"].append(h)
        stats["bm25_only"]["mrrs"].append(rr)
        stats["bm25_only"]["latencies_ms"].append(t_bm25)

        # 2. Dense FAISS-only
        t0 = time.perf_counter()
        dense_docs = faiss_store.similarity_search(query, k=20)
        dense_top = [_doc_to_chunk(d) for d in dense_docs]
        t_faiss = (time.perf_counter() - t0) * 1000.0
        h, rr = _match_rank(dense_top, expected_files, top_k=5)
        stats["faiss_only"]["hits"].append(h)
        stats["faiss_only"]["mrrs"].append(rr)
        stats["faiss_only"]["latencies_ms"].append(t_faiss)

        # 3. Hybrid RRF
        t0 = time.perf_counter()
        rrf_results = hybrid.retrieve(sparse_top, dense_top, top_k=5, k=60)
        rrf_chunks = [r.chunk for r in rrf_results]
        t_rrf = (time.perf_counter() - t0) * 1000.0 + t_bm25 + t_faiss
        h, rr = _match_rank(rrf_chunks, expected_files, top_k=5)
        stats["hybrid_rrf"]["hits"].append(h)
        stats["hybrid_rrf"]["mrrs"].append(rr)
        stats["hybrid_rrf"]["latencies_ms"].append(t_rrf)

        # 4. Hybrid RRF + QueryRewriter
        t0 = time.perf_counter()
        ev = RetrievalEvaluator.evaluate(
            issue_text=query,
            query=query,
            chunks=rrf_chunks,
            scores=[r.score for r in rrf_results],
        )
        final_chunks = rrf_chunks
        if ev.status == "INSUFFICIENT":
            rewritten = QueryRewriter.rewrite(
                issue_text=query,
                current_query=query,
                missing_context=ev.missing_context,
                attempt=1,
            )
            if rewritten and rewritten != query:
                rewrite_triggered += 1
                sp2 = [c for c, _ in bm25.search(rewritten, top_n=20)]
                dn2 = [_doc_to_chunk(d) for d in faiss_store.similarity_search(rewritten, k=20)]
                rrf2 = hybrid.retrieve(sp2, dn2, top_k=5, k=60)
                if rrf2:
                    final_chunks = [r.chunk for r in rrf2]
        t_rw = (time.perf_counter() - t0) * 1000.0 + t_rrf
        h, rr = _match_rank(final_chunks, expected_files, top_k=5)
        stats["hybrid_rrf_rewriter"]["hits"].append(h)
        stats["hybrid_rrf_rewriter"]["mrrs"].append(rr)
        stats["hybrid_rrf_rewriter"]["latencies_ms"].append(t_rw)

    summary = {
        "dataset_size": len(queries),
        "embedding_backend": embedding_backend_name,
        "top_k": 5,
        "query_rewrites_triggered": rewrite_triggered,
        "methods": {},
    }
    for m in modes:
        n = len(stats[m]["hits"])
        summary["methods"][m] = {
            "recall_at_5": round(sum(stats[m]["hits"]) / n, 4) if n else 0.0,
            "mrr_at_5": round(sum(stats[m]["mrrs"]) / n, 4) if n else 0.0,
            "mean_latency_ms": round(sum(stats[m]["latencies_ms"]) / n, 3) if n else 0.0,
            "p95_latency_ms": _p95(stats[m]["latencies_ms"]),
        }

    out_path = REPO_ROOT / "benchmarks" / "results" / "retrieval_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", choices=["auto", "local", "nvidia"], default="local")
    args = parser.parse_args()
    res = run_benchmark(embeddings_mode=args.embeddings)
    print(json.dumps(res, indent=2))
