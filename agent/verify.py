"""Deterministic verification of the model's output.

Carried over from the Match 4 stack (Table build law, Nov 16): citations
are attached BY CODE from retrieved passage IDs — the model never types
a file path, so a fabricated citation is impossible by construction. The
model cites passages by number and backs each citation with a verbatim
quote; before an answer ships, this module checks, with plain string
rules (no second model):

1. Format — the reply is either the exact abstention, or an ANSWER block
   with at least one EVIDENCE line.
2. Citation validity — every cited [n] is a passage the model was shown.
3. Verbatim quote check — each EVIDENCE quote must appear, verbatim
   (modulo whitespace/case), inside the cited passage's text. If the
   quote lives in a different shown passage, it is re-attributed to its
   true home (citations come from code, not from the model's numbering).
4. Key-token check — the answer's numbers must all appear in the cited
   passages, and at least 60% of its proper names must appear there too.
5. Question-entity grounding — the question's own distinctive tokens
   (codes like TQ-40, ORR-1847) must appear in the cited passages.

A rejection is never papered over: the caller abstains and records why.
"""
from __future__ import annotations

import re

from . import ABSTENTION


class VerificationError(RuntimeError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _norm_number(tok: str) -> str:
    t = tok.strip().replace(",", "").rstrip(".").strip()
    # Pure integers compare by value: "02" in a timestamp and "2" in a
    # question are the same quantity. (Decimals and versions are left
    # untouched — "4.30" is not "4.3".)
    if t.isdigit():
        t = str(int(t))
    return t


def parse_reply(raw: str) -> dict:
    """Return {'kind': 'abstain'} or
    {'kind': 'answer', 'answer': str, 'evidence': {passage_no: quote}}.

    Evidence lines whose marker is the format template's literal
    placeholder — [n] instead of a passage number — are stored under
    negative keys (-1, -2, ...); verify() attributes each to the one
    shown passage that contains the quote verbatim. Models in the
    shipped family copy the template literally (L2 answer line; L3
    Q9 evidence lines), and a placeholder marker carries no passage
    information — but the quote itself does, and citations in this
    stack are attached by code from text, never trusted from the
    model's numbering."""
    text = raw.strip()
    if _norm(ABSTENTION) in _norm(text) and "answer:" not in _norm(text):
        return {"kind": "abstain"}
    m_ans = re.search(r"ANSWER:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if not m_ans:
        raise VerificationError(
            "Reply is neither a clean abstention nor an ANSWER block."
        )
    body = m_ans.group(1).strip()
    parts = re.split(r"\n\s*EVIDENCE:", body, flags=re.IGNORECASE)
    # The graded answer is a single value on a single line. A model
    # that repeats the template ("ANSWER: 4.3.2 [2]\nANSWER: 4.3.2
    # [3]…", seen from the 3B stand-in on merged chain prompts) must
    # not smear the repetition into the shipped answer: keep only the
    # first line, cut at any repeated ANSWER: marker.
    answer = re.split(r"\n|ANSWER:", parts[0].strip(),
                      flags=re.IGNORECASE)[0].strip()
    if not answer:
        raise VerificationError("ANSWER block is empty.")
    evidence: dict[int, str] = {}
    placeholder_key = 0
    if len(parts) > 1:
        ev_text = parts[1]
        for m in re.finditer(r"\[(\d+)\]\s*[\"“](.+?)[\"”]\s*(?:\n|$)",
                             ev_text, re.DOTALL):
            evidence[int(m.group(1))] = m.group(2).strip()
        # Placeholder-marker evidence: EVIDENCE: [n] "<quote>" — the
        # model copied the template's [n] literally instead of writing
        # the passage number. Keep the quote under a negative key;
        # verify() resolves it to its unique verbatim home passage.
        for m in re.finditer(r"\[n\]\s*[\"“](.+?)[\"”]\s*(?:\n|$)",
                             ev_text, re.DOTALL | re.IGNORECASE):
            placeholder_key -= 1
            evidence[placeholder_key] = m.group(1).strip()
        # Span-ID evidence (Table consult, Nov 24): the model may
        # answer an EVIDENCE line with a span reference — [n] S<k> —
        # naming the k-th span of passage n instead of copying text.
        # Stored as a sentinel; verify() resolves it to the span's
        # verbatim text, so the evidence that ships is copied BY CODE
        # and the verbatim gate is never loosened.
        for m in re.finditer(r"\[(\d+)\]\s*S(\d+)\b", ev_text):
            evidence.setdefault(int(m.group(1)),
                                f"\x00SPAN{int(m.group(2))}")
        if not evidence:
            # Recovery: an EVIDENCE line without quotation marks. The
            # text after [n] becomes the quote CANDIDATE — the verbatim
            # substring check in verify() remains the real gate, so a
            # paraphrase still fails; only the punctuation is forgiven.
            # (Format was Match 4's biggest loss bucket and the local
            # sample's joint-biggest: three questions in one run died
            # on unparseable evidence formatting from the small model.)
            for m in re.finditer(r"\[(\d+)\]\s*(\S.*?)\s*(?:\n|$)",
                                 ev_text):
                evidence[int(m.group(1))] = m.group(2).strip()
            for m in re.finditer(r"\[n\]\s*(\S.*?)\s*(?:\n|$)",
                                 ev_text, re.IGNORECASE):
                placeholder_key -= 1
                evidence[placeholder_key] = m.group(1).strip()
    if not evidence:
        qm = re.search(r"[\"“](.+?)[\"”]", answer, re.DOTALL)
        markers = re.findall(r"\[(\d+)\]", answer)
        if qm and markers:
            evidence[int(markers[-1])] = qm.group(1).strip()
            answer = (answer[:qm.start()] + answer[qm.end():]).strip()
    if not evidence:
        # Recovery: the model gave an ANSWER with inline [n] markers
        # but no EVIDENCE section at all (a repeated small-model
        # behaviour: the answer line reads as complete to it). The
        # answer string itself becomes the quote candidate for each
        # cited passage — verify() then requires that string to appear
        # VERBATIM in the cited passage, plus the usual number/name/
        # entity checks. Grounding is unchanged; only the demand that
        # the model also copy a supporting sentence is relaxed, and
        # citations still attach by code from validated passages.
        markers = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
        answer_text = re.sub(r"\[\d+\]", "", answer).strip()
        if markers and answer_text:
            evidence = {n: answer_text for n in markers}
    if not evidence:
        raise VerificationError("No parseable EVIDENCE quotes in reply.")
    return {"kind": "answer", "answer": answer, "evidence": evidence}


def _salient_tokens(answer: str) -> tuple[list[str], list[str]]:
    answer = re.sub(r"\[\d+\]", "", answer)
    numbers = re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", answer)
    names = re.findall(r"(?<![.!?]\s)(?<!^)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})",
                       answer)
    flat = []
    for n in names:
        flat.extend(re.findall(r"[A-Z][a-z]+", n))
    return numbers, flat


_QUESTION_STOPWORDS = {
    "what", "who", "when", "where", "which", "how", "the", "did", "does",
    "is", "in", "on", "of", "for", "a", "an",
}


_CODE_TOKEN_RE = re.compile(
    r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])"
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")


def _question_entities(question: str) -> tuple[list[str], list[str]]:
    codes = _CODE_TOKEN_RE.findall(question)
    names = []
    for i, w in enumerate(re.findall(r"[A-Z][a-z]{2,}", question)):
        if i == 0 and w.lower() in _QUESTION_STOPWORDS:
            continue
        if w.lower() in _QUESTION_STOPWORDS:
            continue
        names.append(w)
    return codes, names


def _question_condition_numbers(question: str) -> list[str]:
    """Free-standing quantities the question conditions its answer
    on ("at 10,000 unit volume", "above 90% load"). Numerals inside
    code tokens (TQ-40, ORR-1847) are entities, not conditions, and
    are stripped first. A question's conditions are part of its
    referent: evidence that never mentions them is about a different,
    unconditioned fact — the mirror of the answer-number gate, which
    already requires the ANSWER's numbers to appear in the cited
    passages. (Nov 24 round 2: the refusal question's guess was a
    real unit cost from a parts sheet — grounded, verbatim, and about
    an unconditioned price; the asked 10,000-unit condition appears
    in no readable passage, so no citation set can satisfy it.)"""
    rest = _CODE_TOKEN_RE.sub(" ", question)
    return [_norm_number(x) for x in
            re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", rest)]


def _spans(text: str) -> list[str]:
    """Candidate evidence spans: lines, then sentence splits of long
    lines. A span is the unit code may attach as verbatim evidence."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) <= 300:
            out.append(line)
        else:
            out.extend(p.strip() for p in
                       re.split(r"(?<=[.!?])\s+", line) if p.strip())
    return out


def _span_supports(span: str, answer: str) -> bool:
    """True when the span, read alone, states the answer's value: the
    full answer string appears, or every number in the answer appears
    together with one of its names, or every dashed code appears."""
    ns = _norm(span)
    na = _norm(re.sub(r"\[\d+\]", "", answer))
    if na and na in ns:
        return True
    numbers, names = _salient_tokens(answer)
    if numbers:
        span_numbers = {_norm_number(x) for x in
                        re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", span)}
        if all(_norm_number(x) in span_numbers for x in numbers):
            if not names or any(_norm(x) in ns for x in names):
                return True
    codes = re.findall(r"\b(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+"
                       r"(?:-[A-Za-z0-9]+)+\b", answer)
    return bool(codes) and all(_norm(c) in ns for c in codes)


def _rescue_quote(cited_no: int, answer: str,
                  by_no: dict[int, dict]) -> tuple[int, str] | None:
    """Find a verbatim span supporting the answer. Prefer the passage
    the model cited; otherwise accept a span when exactly ONE other
    shown passage offers one (ambiguity = no rescue)."""
    for span in _spans(by_no[cited_no]["text"]):
        if _span_supports(span, answer):
            return cited_no, span
    homes: list[tuple[int, str]] = []
    for m, p in by_no.items():
        if m == cited_no:
            continue
        for span in _spans(p["text"]):
            if _span_supports(span, answer):
                homes.append((m, span))
                break
    if len(homes) == 1:
        return homes[0]
    return None


_QUARTER_RE = re.compile(r"\bQ[1-4]\s?FY\s?\d{2}\b", re.IGNORECASE)
_VERSION_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)?\b")
_IDENT_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")


def _squash(s: str) -> str:
    return re.sub(r"[\s\-._·]", "", s.upper())


def expand_answer(answer: str, cited_texts: list[str],
                  question: str = "") -> tuple[str, str | None]:
    """Answer-completeness expansion. Models sometimes emit a FRAGMENT
    of the value the passage prints (a bare '3' for 'Q3 FY27', '4.3'
    for '4.3.2', '2214' for 'ORR-FAN-2214-B'). When the cited passages
    contain exactly ONE complete value of the shape the question asks
    for and the fragment is a component of it, expand to the value as
    printed. Uniqueness is the safety: zero or two candidates = no
    expansion. Returns (answer, fragment) — fragment is None when
    nothing changed."""
    clean = re.sub(r"\[\d+\]", "", answer).strip()
    joined = "\n".join(cited_texts)
    q_low = question.lower()

    def distinct(cands: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for c in cands:
            out[_squash(c)] = re.sub(r"\s+", " ", c).strip()
        return out

    # Fiscal-period guardrail — only when the question asks for a
    # period. The graded value is the COMPLETE period string as
    # printed ("Q3 FY27"); any proper fragment of it ("3", "Q3",
    # "FY27") expands to the full string when exactly one period
    # candidate in the cited passages contains the fragment. A model
    # answer that IS a complete period string is left untouched.
    if "quarter" in q_low or "fiscal" in q_low or " fy" in q_low:
        cands = distinct(_QUARTER_RE.findall(joined))
        a = _squash(clean)
        if a and a not in cands:
            hits = [v for k, v in cands.items() if a in k]
            if len(hits) == 1:
                return hits[0], clean
    # Version-prefix completion — the question asks for a version.
    if re.fullmatch(r"\d+\.\d+", clean) and (
            "version" in q_low or "release" in q_low
            or "firmware" in q_low):
        a = _squash(clean)
        hits = [v for k, v in distinct(_VERSION_RE.findall(joined)).items()
                if k.startswith(a) and k != a]
        if len(hits) == 1:
            return hits[0], clean
    # Identifier-component completion — a fragment that is one
    # hyphen-delimited component of a full part number / code. The
    # fragment must carry a letter+digit mix or be a >=3-digit run, so
    # plain counts and short numbers are never "completed".
    frag = clean.upper()
    if re.fullmatch(r"[A-Z0-9]+", frag) and (
            (any(c.isalpha() for c in frag) and
             any(c.isdigit() for c in frag)) or
            (frag.isdigit() and len(frag) >= 3)):
        hits = []
        for v in distinct(_IDENT_RE.findall(joined)).values():
            if _squash(v) != _squash(clean) and \
                    frag in [p.upper() for p in v.split("-")]:
                hits.append(v)
        if len(hits) == 1:
            return hits[0], clean
    return clean, None


def verify(parsed: dict, passages: list[dict],
           question: str | None = None) -> dict:
    """Check a parsed answer against the passages the model was shown.
    Returns a detail dict including the by-code ``citations`` list.
    Raises VerificationError on any failed check."""
    if parsed["kind"] == "abstain":
        return {"verified": True, "mode": "abstention", "citations": []}
    answer, evidence = parsed["answer"], parsed["evidence"]

    by_no = {p["no"]: p for p in passages}
    # Placeholder-marker resolution (Nov 24 round 2): evidence stored
    # under a negative key carries a quote but no passage number (the
    # model wrote the template's [n] literally). Attribute it BY CODE:
    # the quote must appear verbatim in exactly ONE shown passage —
    # the same uniqueness discipline as re-attribution below. Zero
    # homes (paraphrase/fabrication) or several homes (ambiguous) is
    # a rejection, never a guess. The verbatim gate is unchanged;
    # only the copying hand for the citation changes.
    placeholder_resolved: dict[int, int] = {}
    for n in sorted(k for k in evidence if k < 0):
        quote = evidence.pop(n)
        homes = [m for m, p in by_no.items()
                 if _norm(quote) in _norm(p["text"])]
        if len(homes) != 1:
            raise VerificationError(
                f"Placeholder-cited evidence quote matches "
                f"{len(homes)} shown passages, so it cannot be "
                f"attributed by code: {quote[:80]!r}"
            )
        home = homes[0]
        placeholder_resolved[n] = home
        if home not in evidence:
            evidence[home] = quote
    cited_nos = sorted(evidence.keys())
    for n in cited_nos:
        if n not in by_no:
            raise VerificationError(
                f"Cited passage [{n}] was not among the passages shown."
            )
    for m in (int(x) for x in re.findall(r"\[(\d+)\]", answer)):
        if m not in by_no:
            raise VerificationError(
                f"Inline citation [{m}] is not a shown passage."
            )

    reattributed: dict[int, int] = {}
    rescued: dict[int, int] = {}
    for n, quote in list(evidence.items()):
        if quote.startswith("\x00SPAN"):
            # Span-ID reference: resolve to the span's own text. The
            # span comes from the passage itself, so the verbatim
            # check below passes by construction — the gate is the
            # same; only the copying hand changes (code, not model).
            k = int(quote[5:])
            spans = _spans(by_no[n]["text"])
            if not 1 <= k <= len(spans):
                raise VerificationError(
                    f"Span reference S{k} is out of range for "
                    f"passage [{n}] ({len(spans)} spans)."
                )
            quote = spans[k - 1]
            evidence[n] = quote
        if _norm(quote) in _norm(by_no[n]["text"]):
            continue
        homes = [m for m, p in by_no.items()
                 if _norm(quote) in _norm(p["text"])]
        if len(homes) == 1:
            reattributed[n] = homes[0]
            evidence[homes[0]] = quote
            del evidence[n]
            cited_nos = sorted(evidence.keys())
            continue
        # Quote rescue (Nov 24 improvement run): the model's quote is a
        # paraphrase or a fabrication, but its ANSWER may still be
        # grounded. Citations in this stack are attached by code, never
        # by the model — so let code do the evidence too: search the
        # shown passages for a verbatim span that supports the answer
        # (contains the answer's numbers/codes). Prefer the cited
        # passage; accept exactly one other home. The rescued span is
        # verbatim by construction, and every downstream gate (numbers,
        # names, question entities) still runs against the final cited
        # set — rescue changes WHERE the proof comes from, never
        # WHETHER proof is required.
        rescue = _rescue_quote(n, answer, by_no)
        if rescue is None:
            raise VerificationError(
                f"Evidence quote for [{n}] is not a verbatim substring "
                f"of that passage: {quote[:80]!r}"
            )
        home, span = rescue
        if home != n:
            reattributed[n] = home
            del evidence[n]
        evidence[home] = span
        rescued[n] = home
        cited_nos = sorted(evidence.keys())

    cited_text = "\n".join(by_no[n]["text"] for n in cited_nos)
    numbers, names = _salient_tokens(answer)
    hay_numbers = {
        _norm_number(x)
        for x in re.findall(r"\d[\d,]*(?:\.\d+)?\s?%?", cited_text)
    }
    missing = [x for x in numbers if _norm_number(x) not in hay_numbers]
    if missing:
        raise VerificationError(
            f"Numbers in the answer do not appear in the cited "
            f"passages: {missing}"
        )
    if names:
        hay = _norm(cited_text)
        present = sum(1 for x in names if _norm(x) in hay)
        if present / len(names) < 0.6:
            raise VerificationError(
                f"Only {present}/{len(names)} proper names from the "
                f"answer appear in the cited passages (needs >= 60%)."
            )

    if question:
        q_codes, q_names = _question_entities(question)
        hay = _norm(cited_text)
        missing_codes = [c for c in q_codes if _norm(c) not in hay]
        missing_names = [n for n in q_names if _norm(n) not in hay]
        if missing_codes or missing_names:
            raise VerificationError(
                f"Question entities absent from the cited passages "
                f"(wrong-entity answer): codes={missing_codes} "
                f"names={missing_names}"
            )
        # Condition grounding: the question's own quantities must
        # appear in the cited passages, or the evidence — however
        # verbatim — answers a different, unconditioned question.
        q_conditions = _question_condition_numbers(question)
        if q_conditions:
            missing_q = [x for x in q_conditions
                         if x not in hay_numbers]
            if missing_q:
                raise VerificationError(
                    f"Question conditions absent from the cited "
                    f"passages (evidence does not address the asked "
                    f"condition): {missing_q}"
                )

    citations = []
    for n in cited_nos:
        src = by_no[n]["source"]
        if src not in citations:
            citations.append(src)
    return {
        "verified": True,
        "mode": "answer",
        "citations": citations,
        "cited_passages": cited_nos,
        "numbers_checked": len(numbers),
        "names_checked": len(names),
        "reattributed": reattributed,
        "rescued": rescued,
        "placeholder_resolved": placeholder_resolved,
    }
