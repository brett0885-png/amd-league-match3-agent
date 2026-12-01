"""Match 3 — Retrieval-Augmented Generation agent (AMD AI League).

Answers exact-value questions from a mixed-document corpus (pdf, docx,
xlsx, csv, txt, log, py, png, jpg), cites the exact corpus-relative
files each answer came from — necessity, not relevance — and returns an
empty answer with no citations when the corpus does not contain the
answer. Architecture reuses the Match 4 stack: BM25 lexical retrieval,
greedy single-pass generation, deterministic verification with citations
attached BY CODE from verbatim-quoted passages.
"""

ABSTENTION = "I don't have enough information to answer this question."
