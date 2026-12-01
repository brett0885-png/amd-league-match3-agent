"""Match 3 corpus indexer: walk a mixed-document folder, parse every
readable file into chunks, build BM25 statistics, persist the index.

Adapted from the Match 4 corpus indexer (the version with the Nov 23
defect fixed: per-file try/except so one bad file never kills the walk,
deterministic sorted order, statistics built over exactly the passages
that were stored).

Brief-driven specifics:
- Sources are FILES, cited by corpus-relative path with forward
  slashes ("specs/tq40_datasheet_r2.pdf").
- Files whose name marks them withdrawn/superseded are flagged
  ``deprecated``: retrieval still finds them, but the pipeline demotes
  them when a current document also answers (the r1/r2 datasheet trap).
- Images yield no text here; when a vision extractor is supplied
  (container path: the VLM reads each image ONCE during --index), its
  transcription becomes passages sourced to the image file. Without
  one, images are recorded as vision-pending and questions that depend
  on them abstain — measured, never hidden.
- The walk records every file's fate: indexed / skipped(reason) /
  vision_pending. An empty directory is simply a directory with no
  files; it cannot crash a walk that only iterates files.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from .parsers import IMAGE_EXTS, extract_chunks

INDEX_NAME = ".match3-index.json"
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']+")
DEPRECATED_RE = re.compile(r"withdrawn|superseded|obsolete", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def index_corpus(root: str, index_dir: str | None = None,
                 vision_extract=None) -> dict:
    """Walk `root`, chunk every readable document, build BM25 stats.
    Persists the index JSON (to `index_dir` if given, else in `root`)
    and returns the index dict."""
    root_path = Path(root)
    sources, passages = [], []
    file_status: list[dict] = []
    rel_files = []
    for dirpath, dirs, files in os.walk(root_path):
        dirs.sort()
        for name in sorted(files):
            rel_files.append(Path(dirpath, name))
    for path in rel_files:
        rel = path.relative_to(root_path).as_posix()
        ext = path.suffix.lower()
        deprecated = bool(DEPRECATED_RE.search(path.name))
        if ext in IMAGE_EXTS:
            chunks = []
            if vision_extract is not None:
                try:
                    text = vision_extract(path)
                    if text and text.strip():
                        chunks = [text.strip()]
                except Exception as exc:  # noqa: BLE001
                    file_status.append({
                        "path": rel, "status": "skipped",
                        "reason": f"vision: {type(exc).__name__}: {exc}"})
                    continue
            if not chunks:
                file_status.append({"path": rel, "status": "vision_pending"})
                continue
        else:
            try:
                chunks = extract_chunks(path)
            except Exception as exc:  # noqa: BLE001 — one bad file must
                # not kill the walk (unreadable, encrypted, unknown
                # type, parser blowup). Record it, keep indexing.
                file_status.append({
                    "path": rel, "status": "skipped",
                    "reason": f"{type(exc).__name__}: {exc}"})
                continue
            if not chunks:
                file_status.append({
                    "path": rel, "status": "skipped",
                    "reason": "parser produced no text"})
                continue
        sid = len(sources)
        sources.append({"id": sid, "path": rel, "deprecated": deprecated})
        for chunk in chunks:
            passages.append({
                "id": len(passages), "source_id": sid, "text": chunk})
        file_status.append({
            "path": rel, "status": "indexed", "chunks": len(chunks),
            "deprecated": deprecated})
    if not passages:
        raise ValueError(f"No indexable documents found under {root}")
    doc_len, df, tf = [], Counter(), []
    for p in passages:
        toks = _tokens(p["text"])
        doc_len.append(len(toks))
        counts = Counter(toks)
        tf.append(counts)
        for term in counts:
            df[term] += 1
    index = {
        "root": os.path.abspath(root),
        "sources": sources,
        "passages": passages,
        "doc_len": doc_len,
        "avgdl": sum(doc_len) / max(len(doc_len), 1),
        "df": dict(df),
        "tf": [dict(c) for c in tf],
        "n_docs": len(passages),
        "file_status": file_status,
    }
    out_dir = Path(index_dir) if index_dir else root_path
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / INDEX_NAME, "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False)
    return index


def load_index(root: str, index_dir: str | None = None) -> dict:
    base = Path(index_dir) if index_dir else Path(root)
    path = base / INDEX_NAME
    if not path.exists():
        return index_corpus(root, index_dir=index_dir)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def retrieve(index: dict, query: str, k: int = 6) -> list[dict]:
    """BM25 top-k passages with score > 0. Each result:
    {no, passage_id, source, deprecated, text, score}"""
    q_terms = _tokens(query)
    if not q_terms:
        return []
    n_docs, avgdl = index["n_docs"], index["avgdl"] or 1
    df, tf, doc_len = index["df"], index["tf"], index["doc_len"]
    k1, b = 1.5, 0.75
    scores = [0.0] * n_docs
    for term in set(q_terms):
        dft = df.get(term, 0)
        if not dft:
            continue
        idf = math.log(1 + (n_docs - dft + 0.5) / (dft + 0.5))
        for pid in range(n_docs):
            f = tf[pid].get(term, 0)
            if not f:
                continue
            denom = f + k1 * (1 - b + b * doc_len[pid] / avgdl)
            scores[pid] += idf * (f * (k1 + 1)) / denom
    ranked = sorted(range(n_docs), key=lambda i: -scores[i])
    out = []
    for pid in ranked:
        if scores[pid] <= 0 or len(out) >= k:
            break
        p = index["passages"][pid]
        src = index["sources"][p["source_id"]]
        out.append({
            "no": len(out) + 1,
            "passage_id": pid,
            "source": src["path"],
            "deprecated": bool(src.get("deprecated")),
            "text": p["text"],
            "score": round(scores[pid], 3),
        })
    return out
