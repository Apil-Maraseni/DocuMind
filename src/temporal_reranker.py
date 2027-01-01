"""DocuMind Strategy B. Run after Strategy G and before Strategy H.

    retrieved_chunks = apply_temporal_reranking(
        question, ranked_candidates, retrieved_chunks, selected_documents
    )

Strict gates multi-document use of Strategy B on a unanimous top five.
The query and original chunk dictionaries are never edited. No external dependencies.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

Chunk = dict[str, Any]
SCAN_DEPTH = 15
FINAL_SIZE = 5
MONTHS = ("january february march april may june july august september "
          "october november december").split()
MONTH = "|".join(MONTHS)
PERIOD = re.compile(r"\b(" + MONTH + r")\b", re.I)
COMPARISON = re.compile(r"\b(?:from|since|versus|vs\.?|compared (?:to|with))\s+(" + MONTH + r")\b", re.I)
CHANGE = re.compile(r"\b(?:change|changed|rise|rose|fall|fell|increase|decrease|decline|drop|grow)\b", re.I)
TREND = re.compile(r"\b(?:unchanged|held(?: steady)?|remained(?: stable)?|rose|fell|increased|decreased|declined|dropped|grew|stayed|was stable|did not change)\b", re.I)
VALUE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?\s*(?:%|percent\b|million\b|billion\b|points?\b)",re.I)
STOP = set("a an the how much many what was were is are it did does do that this and or in for of at by from since compared to with versus vs change changed rise rose fall fell increase decrease decline drop grow overall total its has have had between month previous last".split())


def intent(question):
    """Return the target month and metric tokens for adjacent-month comparisons."""
    q = question.lower()
    periods = PERIOD.findall(q)
    comparison = COMPARISON.search(q)
    if len(periods) != 2 or not comparison or not CHANGE.search(q):
        return None
    if comparison[1] != periods[1] or re.search(r"\d", q):
        return None
    months = MONTHS
    if (months.index(periods[0]) - months.index(periods[1])) % 12 != 1:
        return None
    terms = [w for w in re.findall(r"[a-z]+", q) if w not in STOP and w not in months]
    if not 1 <= len(terms) <= 4:
        return None
    return periods[0], terms


def match(text, spec):
    """Find a sentence matching the frozen Strategy A evidence rule."""
    month, terms = spec
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        low = sentence.lower()
        if month not in PERIOD.findall(low):
            continue
        # Keep the metric, direction and value together. Ignore subgroup lists.
        if re.search(r"\b(?:among|subgroups?|groups?|respectively|forecast|projected)\b", low):
            continue
        words = set(re.findall(r"[a-z]+", low))
        if not all(w in words for w in terms):
            continue
        for trend in TREND.finditer(low):
            left = low[max(0, trend.start()-75):trend.start()]
            if not all(re.search(r"\b"+w+r"\b", left) for w in terms):
                continue
            if re.search(r"\b(?:not|for|among|excluding)\b", left.split(terms[-1])[-1]):
                continue
            value = VALUE.search(low, trend.end(), trend.end()+48)
            if value and not re.search(r"[;:]",low[trend.end():value.start()]):
                return sentence.strip()
    return None



PREFIX = re.compile(
    r"^\s*(?:compared\s+(?:to|with)|versus|vs\.?)\s+(?P<prior>"
    + MONTH + r")\b\s*,?\s+(?P<body>.+?)\s*[?.!]*$", re.I
)


def normalize(q: str) -> str:
    """Move a leading comparison to the end for rule matching only."""
    if intent(q) or len(PERIOD.findall(q)) != 2:
        return q
    m = PREFIX.fullmatch(q)
    if not m:
        return q
    candidate = f"{m['body']} from {m['prior']}?"
    return candidate if intent(candidate) else q


def apply_temporal_reranking(
    question: str,
    ranked_candidates: Sequence[Chunk],
    retrieved_chunks: Sequence[Chunk],
    selected_documents: Sequence[Chunk],
    *,
    enabled: bool = True,
    strict_multidoc: bool = True,
) -> list[Chunk]:
    """Use Strategy B directly for one PDF, or via Strict for multiple PDFs.

    strict_multidoc=False reproduces the previous multi-document baseline.
    The public original rank is global. Strict also records the local rank.
    """
    if len(selected_documents) <= 1:
        return _strategy_b(question, ranked_candidates, retrieved_chunks,
                           selected_documents, enabled=enabled)

    final = list(retrieved_chunks)
    if not enabled or not strict_multidoc or len(final) != FINAL_SIZE:
        return final
    if not isinstance(question, str) or not intent(normalize(question)):
        return final

    # Reject ambiguous selections and rankings from outside the selection.
    docs = {}
    for doc in selected_documents:
        uid = doc.get("document_id")
        if not uid or uid in docs:
            return final
        docs[uid] = doc

    target = final[0].get("document_id")
    if target not in docs or any(c.get("document_id") != target for c in final):
        return final

    # Strict needs the untouched global prefix. In this case the same five
    # chunks also lead the document-local ranking. Strategy B checks all
    # existing table flags, local indices and duplicate IDs before promotion.
    prefix = ranked_candidates[:FINAL_SIZE]
    if len(prefix) != FINAL_SIZE or any(
        c.get("document_id") != target or c.get("chunk_index") != f.get("chunk_index")
        for c, f in zip(prefix, final)
    ):
        return final

    local = []
    global_positions = []
    for rank, candidate in enumerate(ranked_candidates, 1):
        uid = candidate.get("document_id")
        if uid not in docs:
            return final
        if uid == target and len(local) < SCAN_DEPTH:
            local.append(candidate)
            global_positions.append(rank)

    result = _strategy_b(question, local, final, [docs[target]])
    if result[-1] is final[-1]:
        return final
    local_rank = result[-1]["temporal_original_rank"]
    result[-1] = dict(result[-1], temporal_local_rank=local_rank,
                      temporal_original_rank=global_positions[local_rank - 1],
                      temporal_strategy="strict_multidoc")
    return result


def _strategy_b(
    question: str,
    ranked_candidates: Sequence[Chunk],
    retrieved_chunks: Sequence[Chunk],
    selected_documents: Sequence[Chunk],
    *,
    enabled: bool = True,
) -> list[Chunk]:
    """Return a new list. Only slot five may change.

    ranked_candidates is the complete cross-encoder ranking before Strategy G.
    retrieved_chunks is the final Strategy G selection. Use original document
    text for matching and retain the promoted candidate's enriched text,
    score, pages, document ID and highlight coordinates for downstream use.
    """
    final = list(retrieved_chunks)
    if (not enabled or len(final) != FINAL_SIZE or len(selected_documents) != 1
            or len(ranked_candidates) <= FINAL_SIZE or not isinstance(question, str)):
        return final
    spec = intent(normalize(question))
    if not spec:
        return final

    doc = selected_documents[0]
    uid = doc.get("document_id")
    chunks = doc.get("chunks")
    if not uid or not chunks:
        return final
    pool = list(ranked_candidates[:SCAN_DEPTH])
    for item in pool + final:
        i = item.get("chunk_index")
        if (item.get("document_id") != uid or type(i) is not int
                or not 0 <= i < len(chunks)):
            return final

    ranking = [c["chunk_index"] for c in pool]
    original = [c["chunk_index"] for c in final]
    if len(set(ranking)) != len(ranking) or original != ranking[:FINAL_SIZE]:
        return final
    if any(c.get("table_expanded") or c.get("table_reconstructed")
           or c.get("outside_candidate_pool") or c.get("temporal_promoted")
           for c in final + pool[:FINAL_SIZE]):
        return final

    # The first match is the highest-ranked one. A hit in the first five
    # already supplies evidence, so the original order is retained.
    for rank, item in enumerate(pool, start=1):
        text = chunks[item["chunk_index"]].get("text")
        if not isinstance(text, str) or not match(text, spec):
            continue
        if rank <= FINAL_SIZE:
            return final
        if not item.get("text") or not item.get("pages"):
            return final
        final[-1] = dict(
            item,
            temporal_promoted=True,
            temporal_original_rank=rank,
            temporal_replaced_chunk_index=original[-1],
        )
        return final
    return final


def _self_test():
    from copy import deepcopy

    q = "How did December unemployment change from November?"
    reversed_q = "Compared to November, how did unemployment change in December?"
    assert intent(normalize(reversed_q)) == intent(q)
    assert not intent(normalize("Compared with March, how did inflation change in May?"))
    assert not intent(normalize("Compared to November, how did unemployment change in December 2025?"))
    assert intent(normalize("Versus December, how did January inflation change?"))
    assert not match("In December unemployment for women held at 3.3 percent.", intent(q))
    assert not match("Unemployment held at 3.7 percent in November.", intent(q))

    chunks = [dict(text="Other material.") for _ in range(16)]
    chunks[10]["text"] = "The unemployment rate held at 3.7 percent in December."
    doc = dict(document_id="demo", chunks=chunks)
    ranked = [dict(document_id="demo", chunk_index=i, filename="demo.pdf",
                   pages=[i+1], locations=[], rerank_score=20-i,
                   text="Heading\\n"+c["text"]) for i,c in enumerate(chunks)]
    top = ranked[:5]
    before = deepcopy((doc, ranked, top))
    for question in (q, reversed_q):
        result = apply_temporal_reranking(question, ranked, top, [doc])
        assert result[:4] == top[:4] and len(result) == 5
        assert result[-1]["chunk_index"] == 10 and result[-1]["temporal_original_rank"] == 11
        assert all(result[-1][k] == v for k,v in ranked[10].items())
        assert apply_temporal_reranking(question, ranked, result, [doc]) == result
    assert (doc, ranked, top) == before
    assert apply_temporal_reranking(q, ranked, top, [doc], enabled=False) == top
    assert apply_temporal_reranking(q, ranked, top, [doc, doc]) == top
    mixed = ranked[:10] + [dict(ranked[10], document_id="other")]
    assert apply_temporal_reranking(q, mixed, top, [doc]) == top
    for protected in (top[:4], top + [ranked[5]], top[:4]+[ranked[7]],
                      top[:4]+[dict(top[4], table_expanded=True)]):
        assert apply_temporal_reranking(q, ranked, protected, [doc]) == protected
    # Distractors share local chunk numbers. Local rank 11 becomes global 14.
    other = dict(document_id="other", chunks=deepcopy(chunks))
    foreign = [dict(c, document_id="other") for c in ranked[:3]]
    full = top + foreign + ranked[5:]
    selected = [doc, other]
    snapshot = deepcopy((selected, full, top))
    for selection in (selected, selected[::-1]):
        result = apply_temporal_reranking(q, full, top, selection)
        assert result[:4] == top[:4] and len(result) == 5
        assert result[-1]["document_id"] == "demo"
        assert result[-1]["chunk_index"] == 10
        assert result[-1]["temporal_original_rank"] == 14
        assert result[-1]["temporal_local_rank"] == 11
        assert result[-1]["temporal_replaced_chunk_index"] == 4
        assert apply_temporal_reranking(q, full, result, selection) == result
    assert apply_temporal_reranking(q, full, top, selected, enabled=False) == top
    assert apply_temporal_reranking(q, full, top, selected, strict_multidoc=False) == top
    assert apply_temporal_reranking("What is unemployment?", full, top, selected) == top
    mixed_top = top[:4] + foreign[:1]
    assert apply_temporal_reranking(q, mixed_top + ranked[4:], mixed_top, selected) == mixed_top
    assert apply_temporal_reranking(q, mixed_top + ranked[4:], top, selected) == top
    for flag in ("table_expanded", "table_reconstructed", "outside_candidate_pool", "temporal_promoted"):
        guarded = [dict(top[0], **{flag: True})] + top[1:]
        assert apply_temporal_reranking(q, full, guarded, selected) == guarded
    assert (selected, full, top) == snapshot
    chunks[2]["text"] = chunks[10]["text"]
    assert apply_temporal_reranking(q, ranked, top, [doc]) == top
    chunks[15]["text"] = chunks[10]["text"]
    chunks[2]["text"] = chunks[10]["text"] = "Other material."
    assert apply_temporal_reranking(q, ranked, top, [doc]) == top
    print("Strategy B and Strict self-tests passed.")


if __name__ == "__main__":
    _self_test()
