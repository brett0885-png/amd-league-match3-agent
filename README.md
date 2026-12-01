# Match 3 — Retrieval-Augmented Generation (AMD AI League)

A container that answers exact-value questions from a mixed-document
corpus and returns the exact files each answer comes from — or an
empty answer when the corpus does not contain one.

## How it works

1. **Index (once, before any graded clock).** `app.py --index` walks
   the corpus defensively — every file's fate is recorded, and an
   unreadable, encrypted, unknown-type or empty entry never stops the
   walk. Parsers cover PDF, DOCX (incl. tables), XLSX (per-row),
   CSV (per-row), TXT/LOG, and Python source read as text. Images are
   transcribed once by the vision model at index time, so their text
   becomes searchable passages sourced to the image file. Withdrawn /
   superseded documents are flagged at index time.
2. **Retrieve.** BM25 lexical ranking over the chunks (the same
   indexer core as our Match 4 agent). Passages from superseded files
   are demoted whenever a current document also matches.
3. **Answer.** One greedy generation over the retrieved passages. A
   chain pass follows identifier links (a ticket named in a log, a
   code in a table) into the second file a multi-hop answer needs.
4. **Verify, deterministically.** Citations are attached by code from
   passage IDs — the model never types a path. Before an answer ships,
   plain string checks confirm: every evidence quote is verbatim in
   its cited passage; the answer's numbers and names appear in the
   cited passages; the question's own entities appear there too. Any
   failure → an honest empty answer, never a guess.
5. **Serve.** The container's CMD runs a resident server (model +
   index behind a unix socket); the per-question `app.py` processes
   are thin clients, so the model loads once, not ten times.

## Contract

- Base image: `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0`
  (mandated; dependencies installed with `--no-deps` and the ROCm
  torch build asserted after install, per the brief's torch trap).
- Model: Qwen2.5-VL-3B-Instruct, weights shipped in the image at
  `/models` (no network at evaluation time). A 7B drop-in upgrade is a
  one-line ENV change.
- Invocation and output exactly per the challenge contract:
  `/app/output/<query-id>_output.json` with `answer`, `citations`,
  `confidence` on every response.

## Layout

- `agent/` — parsers, indexer, retrieval, pipeline, verifier, vision,
  the contract CLI (`app.py`) and the resident server (`server.py`).
- `tests/` — the sample-corpus evaluation harness (brief-normalized
  scoring, loss buckets separated: answer vs citation vs format) and a
  local self-check implementing the contract's documented checks.
- `Dockerfile`, `app/requirements.txt` — the submission image.
