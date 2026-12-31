"""DocuMind Strategy G: table headers for ranking, then original table evidence.

Build one index per document from its original chunks. Apply header enrichment
after hierarchical enrichment and before the cross-encoder. Pass the entire
sorted candidate list to expand_table_evidence before selecting the final k.
"""

import re

from src.context_enricher import enrich_candidate

MAX_TABLE_CHUNKS = 6  # Detection limit
MAX_EXPANDED_CHUNKS_PER_TABLE = 3  # Set to None for Strategy E
TABLE_PATTERN = re.compile(
    r"^Table\s+(\d+(?:\.\d+)*)\s*[:.-]\s*(.+)$", re.IGNORECASE
)
SECTION_PATTERN = re.compile(r"^\d+(?:\.\d+)+\s+[A-Z].*$")
DOT_LEADER_PATTERN = re.compile(r"(?:\.\s*){3,}")


def get_section_heading(text):
    """Return a numbered heading only when it starts the chunk."""
    first = text.strip().split("\n", 1)[0].strip()
    return first if SECTION_PATTERN.fullmatch(first) else None


def detect_table(text):
    """Find the first numbered caption and next nonempty line, skipping TOC entries."""
    lines = text.splitlines()
    for pos, line in enumerate(lines):
        caption = line.strip()
        match = TABLE_PATTERN.fullmatch(caption)
        if not match or DOT_LEADER_PATTERN.search(caption):
            continue
        header = next((v.strip() for v in lines[pos + 1:] if v.strip()), "")
        return {
            "number": match.group(1),
            "title": match.group(2),
            "caption": caption,
            "header": header,
            "table_text": "\n".join(lines[pos:]).strip(),
        }
    return None


def build_table_index(chunks):
    """Return (tables, chunk_to_table) for ONE document, as in the experiment.

    A continuation must share the caption chunk's numbered section heading.
    This is a heuristic: prose in that section can also be grouped with a table.
    """
    tables, chunk_to_table = {}, {}
    for index, chunk in enumerate(chunks):
        detected = detect_table(chunk["text"])
        if detected is None:
            continue
        heading = get_section_heading(chunk["text"])
        members = [index]
        if heading:
            stop = min(len(chunks), index + MAX_TABLE_CHUNKS)
            for other in range(index + 1, stop):
                text = chunks[other]["text"]
                if get_section_heading(text) != heading or detect_table(text):
                    break
                members.append(other)

        table_id = str(index)
        tables[table_id] = {
            "table_number": detected["number"],
            "title": detected["title"],
            "caption": detected["caption"],
            "header": detected["header"],
            "section_heading": heading,
            "chunk_indices": members,
            "first_table_text": detected["table_text"],
        }
        for member in members:
            chunk_to_table[member] = table_id
    return tables, chunk_to_table


def build_table_indexes(selected_documents):
    """Convenience wrapper for the backend's list of selected documents."""
    return {
        doc["document_id"]: build_table_index(doc["chunks"])
        for doc in selected_documents
    }


def _table_for(document_id, index, table_indexes):
    entry = table_indexes.get(document_id)
    if entry is None:
        return None
    tables, membership = entry
    return tables.get(membership.get(index))


def enrich_table_candidate(candidate, table_indexes):
    """Prefix continuation chunks only. Preserve original text and source fields."""
    result = candidate.copy()
    index = int(candidate["chunk_index"])
    table = _table_for(candidate["document_id"], index, table_indexes)
    base = candidate.get("text_before_table", candidate["text"])
    result.setdefault("original_text", candidate["text"])
    result["text_before_table"] = base
    result["text"] = base
    result["table_number"] = table["table_number"] if table else None
    result["table_header_enriched"] = False
    if table and index != table["chunk_indices"][0]:
        parts = [table["caption"], table["header"], base]
        result["text"] = "\n\n".join(part for part in parts if part)
        result["table_header_enriched"] = True
    return result


def enrich_table_candidates(candidates, table_indexes):
    """Call after src.context_enricher.enrich_candidates, before reranking."""
    return [enrich_table_candidate(c, table_indexes) for c in candidates]


def _load_fragment(document, index, context_indexes, table_indexes):
    """Load a sibling outside the retrieval pool with its own citation metadata."""
    chunk = document["chunks"][index]
    doc_id = document["document_id"]
    candidate = {
        "document_id": doc_id,
        "filename": document["filename"],
        "chunk_index": index,
        "text": chunk["text"],
        "pages": chunk.get("pages", []),
        "locations": chunk.get("locations", []),
        # No retrieval or model scores exist for out-of-pool siblings.
        "rrf_score": None,
        "cosine_similarity": None,
        "rerank_score": None,
    }
    context = context_indexes.get(doc_id)
    if context is not None:
        candidate = enrich_candidate(candidate, context)
    return enrich_table_candidate(candidate, table_indexes)


def expand_table_evidence(
    ranked_candidates,
    selected_documents,
    table_indexes,
    context_indexes=None,
    final_k=5,
    *,
    max_per_table=MAX_EXPANDED_CHUNKS_PER_TABLE,
):
    """Apply a per-table budget to globally reranked candidates, preserving document order
    within each table. Every unique fragment consumes one position.

    Pass the full ranking so even low-ranked siblings keep their own scores.
    For an out-of-pool sibling, rerank_score is None. The anchor's index is
    recorded separately. Pass context_indexes when heading enrichment is on.
    """
    # None restores the original unrestricted Strategy E.
    if max_per_table is not None and (
        type(max_per_table) is not int or max_per_table < 1
    ):
        raise ValueError("max_per_table must be a positive integer or None")
    if final_k < 0:
        raise ValueError("final_k must be nonnegative")
    if not final_k:
        return []
    docs = {doc["document_id"]: doc for doc in selected_documents}
    contexts = context_indexes or {}
    ranked = {}
    for candidate in ranked_candidates:
        doc_id = candidate["document_id"]
        index = int(candidate["chunk_index"])
        if doc_id not in docs or not 0 <= index < len(docs[doc_id]["chunks"]):
            raise ValueError(f"Invalid candidate for selected documents: {doc_id}/{index}")
        ranked.setdefault((doc_id, index), candidate)

    output, seen = [], set()
    for doc_id, anchor in ranked:
        table = _table_for(doc_id, anchor, table_indexes)
        members = table["chunk_indices"] if table else [anchor]
        # Always use the same source-order prefix, even for later anchors.
        if table and max_per_table is not None:
            members = members[:max_per_table]
        for index in members:
            key = (doc_id, index)
            if key in seen:
                continue
            seen.add(key)
            if key in ranked:
                item = enrich_table_candidate(ranked[key], table_indexes)
            else:
                item = _load_fragment(docs[doc_id], index, contexts, table_indexes)
            item["table_anchor_index"] = anchor if table else None
            item["table_expanded"] = index != anchor
            item["outside_candidate_pool"] = key not in ranked
            output.append(item)
            if len(output) == final_k:
                return output
    return output


