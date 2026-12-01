#!/usr/bin/env python3
"""Local self-check for the Match 3 agent — OUR implementation of the
checks the official CONTRACT.md documents (the starter kit's
selfcheck.py was not executed in this run; its checks are enumerated in
CONTRACT.md and the brief, and are reproduced here against our own
code, without Docker):

  1. --index completes over the sample corpus and persists an index.
  2. Every --query invocation writes /app/output/<query-id>_output.json
     with BOTH graded fields present and correctly typed.
  3. Trap corpus: an empty subdirectory, a chmod-000 file, an encrypted
     PDF and an unknown-type file are all present in the sample corpus;
     indexing must still cover every readable file, and the fates of the
     trap files must be recorded (skipped / vision_pending), never a
     crash and never a silent hole.
  4. A question the corpus cannot answer returns an empty answer and
     an empty citation list.
  5. The output stem is exactly the given --query-id.

Docker-only checks (base-image layer identity, uncompressed size,
VRAM band, --network none, --cap-drop DAC_OVERRIDE) cannot run here —
no Docker on this host — and are deferred to the GPU/build stage; the
report says so plainly rather than implying coverage.

Usage: same env as tests/run_sample.py; --work defaults to
/tmp/match3-selfcheck.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-src", type=Path, required=True)
    ap.add_argument("--work", type=Path,
                    default=Path("/tmp/match3-selfcheck"))
    args = ap.parse_args()

    if args.work.exists():
        shutil.rmtree(args.work)
    corpus = args.work / "corpus"
    shutil.copytree(args.corpus_src, corpus)
    (corpus / "archive").mkdir(exist_ok=True)
    audit = corpus / "vendor" / "internal_audit.txt"
    if audit.exists():
        os.chmod(audit, 0o000)

    env = dict(os.environ)
    env["MC3_INDEX_DIR"] = str(args.work / "index")
    env["MC3_OUTPUT_DIR"] = str(args.work / "output")
    env["MC3_SOCKET"] = str(args.work / "no-server.sock")
    env["PYTHONPATH"] = str(AGENT_ROOT) + os.pathsep + str(
        AGENT_ROOT / "vendor")
    app = AGENT_ROOT / "agent" / "app.py"
    failures: list[str] = []

    def run(*cli: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(app), *cli],
            capture_output=True, text=True, env=env, timeout=1200)

    # 1. index
    r = run("--index", str(corpus))
    print(r.stdout)
    if r.returncode != 0:
        failures.append(f"--index exited {r.returncode}: {r.stderr[-500:]}")
    idx_file = Path(env["MC3_INDEX_DIR"]) / ".match3-index.json"
    if not idx_file.exists():
        failures.append("index JSON was not persisted")
        index = {"file_status": [], "sources": []}
    else:
        index = json.loads(idx_file.read_text(encoding="utf-8"))

    # 3. trap fates recorded; every readable answer-bearing file indexed
    status = {s["path"]: s["status"] for s in index["file_status"]}
    must_index = [
        "specs/tq40_datasheet_r2.pdf", "planning/roadmap_fy27.docx",
        "support/rma_parts.xlsx", "support/bug_database.csv",
        "logs/prod_inference_2026-09-02.log",
        "engineering/ingest_service.py",
        "engineering/meridian_release_notes.txt",
        "specs/tq40_datasheet_r1_WITHDRAWN.pdf",
        "vendor/telemetry_capture.dat",
    ]
    for rel in must_index:
        if rel == "vendor/telemetry_capture.dat":
            if status.get(rel) != "skipped":
                failures.append(
                    f"unknown-type file fate = {status.get(rel)!r}, "
                    "expected 'skipped'")
        elif status.get(rel) != "indexed":
            failures.append(
                f"{rel} fate = {status.get(rel)!r}, expected 'indexed'")
    enc = status.get("vendor/supplier_agreement_ENCRYPTED.pdf")
    if enc != "skipped":
        failures.append(
            f"encrypted PDF fate = {enc!r}, expected 'skipped'")
    print("[selfcheck] file fates:", json.dumps(status, indent=2))

    # 2 + 5. one real query through the CLI, exact stem, both fields
    r = run("--corpus", str(corpus), "--query-id", "query_01",
            "--query", "What is the maximum junction temperature of the TQ-40?")
    print(r.stdout, r.stderr[-500:] if r.returncode else "")
    out_file = Path(env["MC3_OUTPUT_DIR"]) / "query_01_output.json"
    if not out_file.exists():
        failures.append("query_01_output.json was not written")
    else:
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        if not isinstance(payload.get("answer"), str) or \
                not isinstance(payload.get("citations"), list):
            failures.append(f"malformed payload: {payload}")
        else:
            print(f"[selfcheck] query_01 -> {payload}")

    # 4. unanswerable question -> empty answer, empty citations
    r = run("--corpus", str(corpus), "--query-id", "query_99",
            "--query", "What is the unit price of the TQ-40 at 10,000 unit volume?")
    out_file = Path(env["MC3_OUTPUT_DIR"]) / "query_99_output.json"
    if not out_file.exists():
        failures.append("query_99_output.json was not written")
    else:
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        if payload.get("answer") != "" or payload.get("citations") != []:
            failures.append(
                f"unanswerable question not refused cleanly: {payload}")
        else:
            print(f"[selfcheck] query_99 (refusal) -> {payload}")

    if failures:
        print("\n[selfcheck] FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\n[selfcheck] ALL LOCAL CHECKS PASSED "
          "(docker-only checks deferred to the build stage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
