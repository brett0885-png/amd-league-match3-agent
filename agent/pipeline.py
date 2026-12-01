"""Match 3 pipeline: retrieve -> demote superseded -> generate (greedy)
-> verify -> answer or abstain, with one chain (second-hop) pass.

Gates, in order (build law carried from Match 4 — the safety lives in
the deterministic verifier and the gates, not in prompt verbosity):

  G0 retrieval   no passage scored above zero -> abstain
  G1 pre-gen     retrieved text too thin to ground an answer -> abstain
                 WITHOUT spending an LLM call
  G2 model flag  the model itself returns the abstention sentence
  G3 post-verify citation/quote/key-token/entity checks fail -> abstain,
                 reason recorded

Match 3 specifics on top of the Match 4 corpus pipeline:

- SUPERSEDED DEMOTION: passages from files flagged deprecated
  (WITHDRAWN / SUPERSEDED in the name) are dropped from the prompt when
  at least two current passages were also retrieved. The sample corpus's
  r1 datasheet carries a real but withdrawn value; citing it is wrong.
  If ONLY deprecated passages match, they are kept — a historical
  question may legitimately be answered from them — and the demotion
  decision is recorded either way.

- CHAIN PASS (multi-hop): some questions are answerable only through an
  identifier that lives in a first file (the log names ticket ORR-1847;
  only the bug database carries the fixed-in version, worded so the
  question's own terms do not retrieve it). After the first pass, the
  pipeline collects identifier-shaped tokens (ORR-1847, E7731, part
  numbers) that appear in the retrieved passages but NOT in the
  question, retrieves again with each identifier, and — when new files
  surface — regenerates over the merged passage set. The chain result
  replaces the first result only when it verifies AND (the first pass
  failed to answer OR the chain's citation set is a strict superset).
  Citations remain exactly the files the verified evidence came from:
  necessity, by construction.
"""
from __future__ import annotations

import re
import time

from . import ABSTENTION
from .corpus import retrieve as corpus_retrieve
from .llm import make_llm
from .verify import VerificationError, expand_answer, parse_reply, verify

SYSTEM_PROMPT = """Answer the question using ONLY the passages below. Reply in this format:
ANSWER: <the exact value from a passage> [n]
EVIDENCE: [n] "<quote copied exactly from passage n>"
Give the value COMPLETELY, exactly as printed, including any prefix or suffix that is part of it — a quarter is "Q3 FY27", not "3"; a part number keeps all of its segments. Copy every EVIDENCE quote character-for-character from its passage; never paraphrase a quote. One EVIDENCE line per cited passage. Cite every passage your answer depends on, and no others. If one passage gave you an identifier (a ticket, code or part number) and another passage gave you the value for it, cite both. If the answer is not in the passages, reply with exactly: I don't have enough information to answer this question."""

RETRY_NOTE = """Your previous reply was rejected by the verifier: {reason}
Reply again in the same format. Copy the EVIDENCE quote character-for-character from the passage — do not shorten, merge or paraphrase it — and give the answer value COMPLETELY, exactly as printed, with any prefix or suffix that belongs to it. If the passages do not actually contain the answer, reply with exactly the abstention sentence instead of guessing."""

IDENT_RE = re.compile(r"\b(?:[A-Z]{2,}-\d{3,}|\bE\d{4}\b|[A-Z]{3,}-[A-Z0-9-]*\d[A-Z0-9-]*)\b")


import os

_SPAN_IDS = os.environ.get("MC3_SPAN_IDS", "0") == "1"


def _build_user_prompt(question: str, passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        if _SPAN_IDS:
            # Number each passage's spans (same enumeration the
            # verifier uses) so the model can cite evidence by span
            # ID instead of copying text.
            from .verify import _spans

            body = "\n".join(f"S{i + 1}: {s}"
                             for i, s in enumerate(_spans(p["text"])))
            blocks.append(f"[{p['no']}] (source: {p['source']})\n{body}")
        else:
            blocks.append(f"[{p['no']}] (source: {p['source']})\n{p['text']}")
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def _attempt(question: str, passages: list[dict], raw: str) -> dict:
    """Parse + verify one raw reply. Returns an outcome dict; a
    verify_failed dict carries the rejection reason for the retry."""
    try:
        parsed = parse_reply(raw)
        if parsed["kind"] == "abstain":
            return {"outcome": "abstained", "gate": "model",
                    "answer": "", "citations": [], "raw": raw}
        detail = verify(parsed, passages, question=question)
    except VerificationError as exc:
        return {"outcome": "verify_failed", "gate": "verify",
                "answer": "", "citations": [],
                "verification": {"verified": False, "reason": str(exc)},
                "raw": raw}
    # Strip citation markers from the shipped answer ("the value
    # only"): numeric markers [1], and the placeholder form [n] some
    # models emit when copying the format template literally (L2 run:
    # Qwen2.5-VL answered "4.3.2 [n]" — a correct value scored wrong
    # on a formatting artifact).
    answer = re.sub(r"\s+", " ",
                    re.sub(r"\[(?:\d+|n|N)\]", "",
                           parsed["answer"])).strip()
    # Answer-completeness expansion: a fragment answer is completed
    # from the cited passages when exactly one full value fits.
    cited_texts = [p["text"] for p in passages
                   if p["no"] in detail["cited_passages"]]
    expanded, fragment = expand_answer(answer, cited_texts, question)
    if fragment is not None:
        detail = dict(detail, answer_expanded_from=fragment)
        answer = expanded
    return {"outcome": "answered", "gate": None,
            "answer": answer,
            "citations": detail["citations"],
            "verification": detail, "raw": raw}


def _generate_and_verify(question: str, passages: list[dict], llm) -> dict:
    system = SYSTEM_PROMPT
    if _SPAN_IDS:
        system += ("\nInstead of copying a quote, an EVIDENCE line "
                   "may name the span that supports the answer, in "
                   "the form: EVIDENCE: [n] S<k>.")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": _build_user_prompt(question, passages)},
    ]
    raw = llm.chat(messages)
    out = _attempt(question, passages, raw)
    if out["outcome"] != "verify_failed":
        return out
    # Corrective retry (Nov 24 improvement run): small models lose
    # questions to reply-format variance — a paraphrased quote, a
    # truncated value — not to missing knowledge. One retry with the
    # verifier's own rejection reason named is a general fix: it costs
    # an extra call only on the failure path, and the retry must pass
    # the same gates as any first attempt.
    reason = out["verification"]["reason"]
    retry_messages = messages + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": RETRY_NOTE.format(reason=reason)},
    ]
    raw2 = llm.chat(retry_messages)
    out2 = _attempt(question, passages, raw2)
    out2["retried"] = True
    if out2["outcome"] == "verify_failed":
        out2["verification"] = dict(
            out2["verification"],
            first_reason=reason)
    return out2


def _demote_deprecated(passages: list[dict]) -> tuple[list[dict], bool]:
    # Drop deprecated (withdrawn/superseded) passages whenever at least
    # one current passage was retrieved. The sample's r1 datasheet
    # carries a real but withdrawn value; with the current document in
    # hand, the withdrawn one can only poison the citation set. Only
    # when NOTHING current matches do deprecated passages stay (a
    # question genuinely about the old document), and the decision is
    # recorded either way. (First sample run: a >=2-current threshold
    # let r1 survive beside r2 and the model cited both — citation
    # bucket loss on a correct answer.)
    current = [p for p in passages if not p.get("deprecated")]
    if current and len(current) < len(passages):
        kept = []
        for p in current:
            q = dict(p)
            q["no"] = len(kept) + 1
            kept.append(q)
        return kept, True
    return passages, False


def _chain_identifiers(question: str,
                       passages: list[dict]) -> tuple[list[str], dict]:
    """Identifier tokens in the retrieved text that the question does
    not itself contain, mapped to the sources each was found in
    (ident -> home sources). Homes are tracked PER IDENTIFIER: the
    chain-preference rule may only use the homes of identifiers that
    actually produced a hop — a corpus-wide home set is so broad it
    includes decoy files and blocks the rule entirely (V2's Q9)."""
    q_up = question.upper()
    homes: dict[str, set[str]] = {}
    for p in passages:
        for m in IDENT_RE.findall(p["text"]):
            tok = m.upper()
            if tok not in q_up:
                homes.setdefault(tok, set()).add(p["source"])
    return list(homes)[:8], homes


def answer_from_corpus(question: str, index: dict, llm=None,
                       k: int = 6) -> dict:
    """Answer one exact-value question from the indexed corpus.
    Returns the League output shape plus diagnostics:
    {answer, citations, confidence, status, gate, hops, ...}"""
    t0 = time.time()
    result: dict = {
        "question": question, "mode": "corpus", "status": None,
        "answer": "", "citations": [], "confidence": 0.0,
        "latency_s": None, "passages": [], "gate": None,
        "verification": None, "error": None, "raw": None,
        "hops": 1, "demoted_deprecated": False, "chain_ids": [],
    }
    passages = corpus_retrieve(index, question, k=k)
    result["passages"] = [{"source": p["source"], "score": p["score"],
                           "deprecated": p["deprecated"]}
                          for p in passages]
    if not passages:
        result.update(status="abstained", gate="retrieval",
                      latency_s=round(time.time() - t0, 2))
        return result
    passages, demoted = _demote_deprecated(passages)
    result["demoted_deprecated"] = demoted
    if sum(len(p["text"]) for p in passages) < 200:
        result.update(status="abstained", gate="pre_gen",
                      verification={"verified": False,
                                    "reason": "retrieved passages too thin"},
                      latency_s=round(time.time() - t0, 2))
        return result

    llm = llm or make_llm()
    try:
        out = _generate_and_verify(question, passages, llm)
    except Exception as exc:  # noqa: BLE001 — LLM failure is loud
        result.update(status="error", error=f"llm: {exc!r}",
                      latency_s=round(time.time() - t0, 2))
        return result
    result["raw"] = out.get("raw")

    # Chain pass: identifiers in the retrieved text that the question
    # itself does not contain are candidate chain links. The scan
    # runs over a WIDER pool (top-12) than the prompt set (top-6):
    # link-bearing chunks are often tiny and rank low — in the sample
    # corpus the log line naming ticket ORR-1847 is a 93-character
    # chunk ranked #8 for the multi-hop question, so a top-6 scan
    # never sees the ticket and the hop can never start (V3 root
    # cause). Discovery breadth is not prompt breadth: the pool only
    # contributes identifiers, never prompt text.
    pool = corpus_retrieve(index, question, k=12)
    chain_ids, ident_homes = _chain_identifiers(question, pool)
    result["chain_ids"] = chain_ids
    if chain_ids:
        extra: list[dict] = []
        operative: list[str] = []
        seen_pid = {p["passage_id"] for p in passages}
        for ident in chain_ids:
            hits = corpus_retrieve(index, ident, k=4)
            fresh = [p for p in hits if p["passage_id"] not in seen_pid]
            # An identifier is OPERATIVE when following it surfaces a
            # passage that was not already shown AND that literally
            # contains it. (Pre-fix trigger required a whole new
            # SOURCE: the canonical hop — log names ticket ORR-1847,
            # its row sits in the bug database — lands in a new
            # PASSAGE of a file another chunk of which was already
            # retrieved, so the chain never ran at all. Q9 diagnostic,
            # Nov 24: chain_outcome=None with the ticket unfollowed.)
            if any(ident in p["text"].upper() for p in fresh):
                operative.append(ident)
            for p in fresh:
                extra.append(p)
                seen_pid.add(p["passage_id"])
        # Homes of the identifiers that actually produced a hop.
        chain_homes: set[str] = set()
        for ident in operative:
            chain_homes |= ident_homes.get(ident, set())
        result["chain_homes"] = sorted(chain_homes)
        if extra and operative:
            merged = passages + extra
            merged, demoted2 = _demote_deprecated(merged)
            result["demoted_deprecated"] = demoted or demoted2
            # Renumber the merged set sequentially. Each retrieve()
            # call numbers its own results from 1, so a merged prompt
            # otherwise shows the same [n] for several different
            # passages — citation by number is then meaningless to
            # the model, and the verifier's by-number map collapses
            # (later duplicates overwrite earlier ones). L3 Q9
            # diagnostic (Nov 24): the merged prompt carried FOUR
            # passages labeled [1]; the model fell back to writing
            # the template's literal "[n]" placeholder and its
            # correct answer died in parsing. Unique sequential
            # numbers make prompt, model citations and the verifier's
            # map agree. (_demote_deprecated renumbers only when it
            # drops a passage; this covers every merge.)
            merged = [dict(p, no=i + 1) for i, p in enumerate(merged)]
            try:
                out2 = _generate_and_verify(question, merged, llm)
            except Exception:  # noqa: BLE001 — keep the first result
                out2 = None
            if out2 is not None:
                result["chain_outcome"] = {
                    "outcome": out2["outcome"],
                    "answer": out2.get("answer", ""),
                    "citations": out2.get("citations", []),
                    "reason": (out2.get("verification") or {}).get(
                        "reason"),
                }
            if out2 is not None and out2["outcome"] == "answered":
                # Chain-citation completion runs FIRST, before the
                # replacement rules are evaluated: the files the hop
                # passed through are necessary by the brief's own
                # definition — removing the identifier's home file
                # makes the answer unreachable — but models routinely
                # cite only the resolution file (the bug database)
                # and drop the home (the log that named the ticket).
                # Completing after the rules was circular (V4): the
                # home rule requires the chain to cite >= 2 sources,
                # the model's raw chain citations were a single file,
                # so the rule never fired and completion never ran.
                cited_srcs = set(out2["citations"])
                merged_srcs = {p["source"] for p in merged}
                homes_add: set[str] = set()
                for ident in operative:
                    if any(p["source"] in cited_srcs
                           and ident in p["text"].upper()
                           for p in merged):
                        homes_add |= ident_homes.get(ident, set())
                completed = cited_srcs | (homes_add & merged_srcs)
                if completed != cited_srcs:
                    result["chain_citations_completed"] = sorted(
                        completed - cited_srcs)
                    out2 = dict(out2, citations=sorted(completed))
                superset = set(out["citations"]) < set(out2["citations"])
                # Chain-preference rule (Nov 24 improvement run): a
                # verified chain answer also wins when the first pass
                # answered WITHOUT touching the identifier's home
                # source and the chain answer cites that home plus at
                # least one more source. Run V1's Q9 loss: the first
                # pass shipped the release-notes decoy (verbatim quote,
                # all gates green) while the chain held the correct
                # log + bug-database pair — {log, bugdb} is not a
                # superset of {release notes}, so the old rule kept
                # the decoy. The home-source condition is the guard
                # for single-hop questions: there the first answer
                # normally cites a home source itself (the identifier
                # lives in its own evidence), so the rule stays out.
                chain_cites = set(out2["citations"])
                home_rule = (
                    out["outcome"] == "answered"
                    and len(chain_cites) >= 2
                    and chain_cites & chain_homes
                    and not (set(out["citations"]) & chain_homes)
                    and chain_cites != set(out["citations"]))
                if out["outcome"] != "answered" or superset or home_rule:
                    out = out2
                    result["hops"] = 2
                    result["raw"] = out2.get("raw")
                    result["passages"] = [
                        {"source": p["source"], "score": p["score"],
                         "deprecated": p["deprecated"]} for p in merged]

    if out["outcome"] == "abstained":
        result.update(status="abstained", gate="model",
                      latency_s=round(time.time() - t0, 2))
        return result
    if out["outcome"] == "verify_failed":
        result.update(status="abstained", gate="verify",
                      verification=out["verification"],
                      latency_s=round(time.time() - t0, 2))
        return result
    result.update(
        status="answered", answer=out["answer"],
        citations=out["citations"], confidence=0.9,
        verification=out["verification"],
        latency_s=round(time.time() - t0, 2))
    return result

