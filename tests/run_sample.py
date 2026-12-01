#!/usr/bin/env python3
"""Match 3 sample evaluation — the house discipline: sample first,
against the real thing, fail loudly, no silent fallback.

Runs the agent end-to-end over the starter kit's SAMPLE corpus and its
ten sample questions (expected answers + exact citations are published
in the kit), and scores with the brief's own rules:

- answers compared after normalization (uppercase, whitespace removed,
  characters - . · _ removed); published aliases also accepted;
- citations compared as an EXACT SET of corpus-relative paths;
- a question scores only when BOTH are right; failures are bucketed as
  answer_wrong / citation_wrong / both_wrong so the loss pattern is
  visible (the Match 4 lesson: separate the buckets or you fix the
  wrong thing).

The corpus is copied to a scratch dir first and the two zip-proof
traps are recreated with plain filesystem operations (empty directory;
chmod 000 file). Corpus documents are DATA: parsed as text, never
executed — including the .py file, whose constant is one of the
answers.

Usage (with the Match 4 venv interpreter, which carries llama-cpp):
  LLM_BACKEND=llama_cpp \
  LLM_GGUF_PATH=<match4-agent>/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  python3 tests/run_sample.py --corpus-src <kit>/mc3-corpus \
      --questions <kit>/sample-questions.json --work /tmp/match3-sample
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AGENT_ROOT))
sys.path.insert(0, str(AGENT_ROOT / "vendor"))

from agent.corpus import index_corpus  # noqa: E402
from agent.llm import make_llm  # noqa: E402
from agent.pipeline import answer_from_corpus  # noqa: E402


def normalize(s: str) -> str:
    s = s.upper()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[-.·_]", "", s)
    return s


def answer_matches(got: str, expected: str, aliases: list[str]) -> bool:
    if normalize(got) == normalize(expected):
        return True
    return any(normalize(got) == normalize(a) for a in aliases)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-src", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/tmp/match3-sample"))
    ap.add_argument("--out", type=Path,
                    default=AGENT_ROOT / "results" / "sample_results.json")
    ap.add_argument("--vision", action="store_true",
                    help="attach the configured vision extractor at "
                         "index time (production flow: images are "
                         "transcribed once, then answered from text)")
    args = ap.parse_args()

    if not os.environ.get("LLM_GGUF_PATH") and \
            os.environ.get("LLM_BACKEND") == "llama_cpp":
        print("LOUD FAILURE: LLM_BACKEND=llama_cpp but LLM_GGUF_PATH "
              "is not set.", file=sys.stderr)
        return 2

    # Fresh scratch copy of the corpus (documents are data).
    corpus = args.work / "corpus"
    if args.work.exists():
        shutil.rmtree(args.work)
    shutil.copytree(args.corpus_src, corpus)
    # Recreate the traps the way setup.sh documents them (own commands,
    # not the kit's script): the empty directory, and the unreadable
    # file. As root, mode bits do not block reads (DAC_OVERRIDE) — the
    # indexer's per-file record shows which fate the file actually got,
    # and the report states it plainly either way.
    (corpus / "archive").mkdir(exist_ok=True)
    audit = corpus / "vendor" / "internal_audit.txt"
    if audit.exists():
        os.chmod(audit, 0o000)

    spec = json.loads(args.questions.read_text(encoding="utf-8"))
    extractor = None
    if args.vision:
        from agent.vision import make_vision_extractor

        extractor = make_vision_extractor()
        print(f"[sample] vision extractor: "
              f"{type(extractor).__name__ if extractor else None}")
    index = index_corpus(str(corpus), index_dir=str(args.work / "index"),
                         vision_extract=extractor)
    print(f"[sample] indexed {len(index['passages'])} passages from "
          f"{len(index['sources'])} files")
    for st in index["file_status"]:
        print(f"[sample]   {st['status']:>14}  {st['path']}"
              + (f"  ({st['reason']})" if st.get("reason") else ""))
    if not index["passages"]:
        print("LOUD FAILURE: index is empty.", file=sys.stderr)
        return 2

    llm = make_llm()
    rows, buckets = [], {"correct": 0, "answer_wrong": 0,
                         "citation_wrong": 0, "both_wrong": 0}
    for q in spec["queries"]:
        out = answer_from_corpus(q["query"], index, llm=llm)
        a_ok = answer_matches(out["answer"], q["expected_answer"],
                              q.get("answer_aliases", []))
        c_ok = set(out["citations"]) == set(q["expected_citations"])
        if a_ok and c_ok:
            bucket = "correct"
        elif a_ok:
            bucket = "citation_wrong"
        elif c_ok:
            bucket = "answer_wrong"
        else:
            bucket = "both_wrong"
        buckets[bucket] += 1
        rows.append({
            "n": q["n"], "query": q["query"], "category": q["category"],
            "expected_answer": q["expected_answer"],
            "got_answer": out["answer"],
            "expected_citations": q["expected_citations"],
            "got_citations": out["citations"],
            "bucket": bucket, "status": out["status"],
            "gate": out["gate"], "hops": out["hops"],
            "latency_s": out["latency_s"],
            "verification": out["verification"],
            "raw": out.get("raw"),
            "chain_ids": out.get("chain_ids"),
            "chain_homes": out.get("chain_homes"),
            "chain_outcome": out.get("chain_outcome"),
        })
        print(f"[sample] Q{q['n']:>2} {bucket:<15} "
              f"ans={out['answer']!r} cites={out['citations']} "
              f"({out['latency_s']}s, hops={out['hops']})")

    total = len(spec["queries"])
    score = buckets["correct"]
    print(f"\n[sample] SCORE {score}/{total} "
          f"({score * 20}/{total * 20} harness points)  buckets={buckets}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"score": score, "total": total, "buckets": buckets,
         "file_status": index["file_status"], "rows": rows},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sample] results -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
