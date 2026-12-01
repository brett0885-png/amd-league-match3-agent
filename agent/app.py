#!/usr/bin/env python3
"""Match 3 submission entry point — the two-phase contract.

Phase 1 (once, before any graded clock):
    python3 /app/app.py --index /app/corpus
    Parses and indexes the whole corpus and PERSISTS the index under
    MC3_INDEX_DIR (default /app/index). In the container this runs
    while the resident server (server.py) holds the model; the index
    pass also performs the one-time vision transcription of images.

Phase 2 (once per question, a NEW process each time):
    python3 /app/app.py --corpus /app/corpus --query-id query_01 \
        --query "What is the maximum junction temperature of the TQ-40?"
    Writes /app/output/query_01_output.json:
    {"answer": "94", "citations": ["specs/tq40_datasheet_r2.pdf"],
     "confidence": 0.9}
    The output stem is the GIVEN --query-id, never derived from the
    question. Both graded fields are present on every response,
    including refusals ({"answer": "", "citations": [], ...}) — a
    missing field is malformed and scores zero.

Per-question path: if the resident server's unix socket exists, this
script is a thin client (the model is loaded ONCE by the server, not
ten times). Otherwise it answers in-process — correct but slow; that
fallback exists for local testing, and the container always runs the
server.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.corpus import index_corpus, load_index  # noqa: E402
from agent.pipeline import answer_from_corpus  # noqa: E402

OUTPUT_DIR = Path(os.environ.get("MC3_OUTPUT_DIR", "/app/output"))
INDEX_DIR = os.environ.get("MC3_INDEX_DIR", "/app/index")
SOCKET_PATH = os.environ.get("MC3_SOCKET", "/app/run/match3.sock")


def do_index(corpus: Path) -> int:
    from agent.vision import make_vision_extractor

    extractor = None
    try:
        extractor = make_vision_extractor()
    except Exception as exc:  # noqa: BLE001 — index text now; vision
        # failure is recorded per-file by the indexer, not fatal here.
        print(f"[index] WARNING: vision extractor unavailable: {exc!r}",
              flush=True)
    index = index_corpus(str(corpus), index_dir=INDEX_DIR,
                         vision_extract=extractor)
    for st in index["file_status"]:
        print(f"[index] {st['status']:>14}  {st['path']}"
              + (f"  ({st.get('reason', '')})" if st.get("reason") else "")
              + (f"  chunks={st['chunks']}" if st.get("chunks") else ""),
              flush=True)
    print(f"[index] {len(index['passages'])} passages from "
          f"{len(index['sources'])} files", flush=True)
    return 0


def ask_server(query: str) -> dict | None:
    if not os.path.exists(SOCKET_PATH):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(25)
            s.connect(SOCKET_PATH)
            s.sendall((json.dumps({"query": query}) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        return json.loads(buf.decode())
    except Exception as exc:  # noqa: BLE001 — fall back to in-process
        print(f"[query] server path failed ({exc!r}); in-process",
              file=sys.stderr, flush=True)
        return None


def do_query(corpus: Path, query_id: str, query: str) -> int:
    payload = ask_server(query)
    if payload is None:
        index = load_index(str(corpus), index_dir=INDEX_DIR)
        out = answer_from_corpus(query, index)
        payload = {"answer": out["answer"], "citations": out["citations"],
                   "confidence": out["confidence"]}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / (query_id + "_output.json")
    # Written whole, never streamed: a partially-written file read
    # mid-flush parses as invalid JSON and scores the question zero.
    out_path.write_text(json.dumps(payload, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[query] {query_id}: {payload}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    help="build the index over this corpus, then exit")
    ap.add_argument("--corpus", type=Path, help="corpus root for a query")
    ap.add_argument("--query-id", help="output stem the harness assigns")
    ap.add_argument("--query", help="the question to answer")
    args = ap.parse_args()

    if args.index is not None:
        return do_index(args.index)
    if args.corpus is None or args.query is None or not args.query_id:
        ap.error("a query needs --corpus, --query-id and --query")
    try:
        return do_query(args.corpus, args.query_id, args.query)
    except Exception as exc:  # noqa: BLE001 — loud in the log; the file
        # still carries both graded fields so one bad question cannot
        # masquerade as a malformed-response zero for the wrong reason.
        print(f"[query] ERROR: {exc!r}", file=sys.stderr, flush=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / (args.query_id + "_output.json")).write_text(
            json.dumps({"answer": "", "citations": [], "confidence": 0.0},
                       ensure_ascii=False), encoding="utf-8")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
