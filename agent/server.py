#!/usr/bin/env python3
"""Resident model server for the Match 3 container.

The harness starts a NEW PROCESS for every question. Loading a
multi-GB model inside each of those processes blows the 30 s
per-question budget ten times over — the brief names this the single
most likely reason a working solution times out. So the container's
CMD starts this server once: it loads the persisted index and the
model, holds both in memory, and serves answers over a unix socket.
app.py is then a thin client that connects, asks, and writes the
output file. If the server is ever down, app.py falls back to
in-process answering (slow, but the run degrades instead of dying).

Protocol: one JSON object per line in, one per line out.
  in : {"query": "..."}
  out: {"answer": "...", "citations": [...], "confidence": 0.9}
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
from pathlib import Path

_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.corpus import load_index  # noqa: E402
from agent.llm import make_llm  # noqa: E402
from agent.pipeline import answer_from_corpus  # noqa: E402

SOCKET_PATH = os.environ.get("MC3_SOCKET", "/app/run/match3.sock")
CORPUS = os.environ.get("MC3_CORPUS", "/app/corpus")
INDEX_DIR = os.environ.get("MC3_INDEX_DIR", "/app/index")


def main() -> int:
    # The harness starts this server (container CMD) BEFORE the corpus
    # exists: it copies the corpus in, runs --index (which persists the
    # index), then asks questions. So the server must tolerate an empty
    # start: it loads the model LAZILY on the first query (which also
    # keeps VRAM free while --index runs its own vision pass), and it
    # reloads the index whenever the persisted index file changes.
    state: dict = {"index": None, "index_mtime": 0.0, "llm": None}
    index_file = Path(INDEX_DIR) / ".match3-index.json"

    def current_index():
        try:
            mtime = index_file.stat().st_mtime
        except OSError:
            return state["index"]
        if state["index"] is None or mtime != state["index_mtime"]:
            state["index"] = load_index(CORPUS, index_dir=INDEX_DIR)
            state["index_mtime"] = mtime
            print(f"[server] index loaded: "
                  f"{len(state['index']['passages'])} passages",
                  flush=True)
        return state["index"]

    def current_llm():
        if state["llm"] is None:
            state["llm"] = make_llm()
            print("[server] model resident", flush=True)
        return state["llm"]

    print(f"[server] up; socket {SOCKET_PATH} "
          f"(model + index load lazily)", flush=True)
    Path(SOCKET_PATH).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCKET_PATH)
    srv.listen(8)
    lock = threading.Lock()  # one generation at a time: deterministic

    def handle(conn: socket.socket) -> None:
        with conn:
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
            try:
                query = json.loads(buf.decode())["query"]
                index = current_index()
                if index is None:
                    raise RuntimeError("no index persisted yet")
                with lock:
                    out = answer_from_corpus(query, index,
                                             llm=current_llm())
                payload = {"answer": out["answer"],
                           "citations": out["citations"],
                           "confidence": out["confidence"]}
            except Exception as exc:  # noqa: BLE001 — loud, well-formed
                print(f"[server] ERROR: {exc!r}", file=sys.stderr,
                      flush=True)
                payload = {"answer": "", "citations": [],
                           "confidence": 0.0}
            conn.sendall((json.dumps(payload, ensure_ascii=False)
                          + "\n").encode())

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,),
                         daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
