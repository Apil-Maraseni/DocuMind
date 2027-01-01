"""DocuMind Strategy H: optional numeric table context after Strategy G.

At document registration:
    indexes[document["document_id"]] = build_reconstruction_index(document)
After final selection, before generation and source formatting:
    retrieved_chunks = append_reconstructed_evidence(retrieved_chunks, indexes)

Index only original chunks. Rebuild on replacement and remove on deletion.
No models, I/O, benchmark labels or changes to existing chunk dictionaries.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal

MAX_EXTRA_CHARS = 1200
MAX_FRAGMENTS = 8
MAX_LINES = 32
MAX_SCAN_CHARS = 6000

_CAPTION = re.compile(
    r"Table\s+([A-Z](?:-\d+)?|\d+(?:\.\d+)*)(?:[.:]|\s+[-–—])\s+(.+)", re.I
)
_LEADER = re.compile(r"\.(?:\s*\.){2,}")
_NUMBER = r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
_NUMBERS = re.compile(_NUMBER + r"(?:\s+" + _NUMBER + r")*")
_ROW = re.compile(
    r"([^\W\d_][\w &'()/,–-]{0,78}?)\s*\.(?:\s*\.){2,}\s*("
    + _NUMBER + r"(?:\s+" + _NUMBER + r"){1,15})(?=\s|$)"
)
_BOUNDARY = re.compile(r"^(?:Table\s|Figure\s|Chapter\s|\d+(?:\.\d+)+\s)", re.I)


@dataclass(frozen=True)
class Row:
    label: str
    values: tuple[str, ...]
    chunk_indices: tuple[int, ...]


@dataclass(frozen=True)
class Table:
    number: str
    caption: str
    header: str
    caption_index: int
    header_index: int
    chunk_indices: tuple[int, ...]
    rows: tuple[Row, ...]
    text: str


@dataclass(frozen=True)
class ReconstructionIndex:
    document_id: str
    filename: str
    tables: tuple[Table, ...]
    # Metadata only for detected fragments.
    origins: dict


def _header(line):
    return (2 <= len(line.split()) <= 24 and len(line) <= 180
            and not line.endswith((".", "!", "?"))
            and not _BOUNDARY.match(line) and not _LEADER.search(line)
            and sum(word[0].isalpha() for word in line.split()) >= 2)


def _parse_rows(parts):
    """Require complete consumption. No skipped text or guessed missing values."""
    spans, pieces, offset = [], [], 0
    for idx, line in parts:
        spans.append((offset, offset + len(line), idx))
        pieces.append(line)
        offset += len(line) + 1
    text = " ".join(pieces)
    cursor, rows, seen = 0, [], set()
    while cursor < len(text):
        match = _ROW.match(text, cursor)
        if not match:
            return ()
        label = match[1].strip()
        values = tuple(match[2].split())
        if label.casefold() in seen or (rows and len(values) != len(rows[0].values)):
            return ()
        seen.add(label.casefold())
        indices = tuple(dict.fromkeys(
            idx for start, end, idx in spans if start < match.end() and end > cursor
        ))
        rows.append(Row(label, values, indices))
        cursor = match.end()
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    return tuple(rows) if len(rows) >= 3 else ()


def _consistent(header, rows):
    # Check arithmetic only for a schema whose column semantics are explicit.
    if " ".join(header.casefold().split()) != "month as first published as revised change":
        return True
    for row in rows:
        if len(row.values) != 3 or any(len(v) > 20 for v in row.values):
            return False
        first, revised, delta = (
            Decimal(v.replace("−", "-").replace(",", "").rstrip("%")) for v in row.values
        )
        if revised - first != delta:
            return False
    return True


def _candidate(lines, pos, number, direction):
    caption_idx, caption = lines[pos]
    n = pos + direction
    if direction == 1:
        if n >= len(lines) or not _header(lines[n][1]):
            return None
        header_idx, header = lines[n]
        n += 1
    parts, size = [], 0
    while 0 <= n < len(lines):
        idx, line = lines[n]
        if not (_LEADER.search(line) or _NUMBERS.fullmatch(line)):
            break
        size += len(line)
        if size > MAX_SCAN_CHARS or len(parts) >= MAX_LINES:
            return None
        parts.append((idx, line))
        n += direction
    if not parts:
        return None
    if direction == -1:
        if n < 0 or not _header(lines[n][1]):
            return None
        header_idx, header = lines[n]
        parts.reverse()
    ids = tuple(sorted({caption_idx, header_idx, *(idx for idx, _ in parts)}))
    if len(ids) > MAX_FRAGMENTS or ids[-1] - ids[0] + 1 != len(ids):
        return None
    rows = _parse_rows(parts)
    if not rows or not _consistent(header, rows):
        return None
    rendered = "\n".join([caption, header] + [
        " | ".join((r.label, *r.values)) for r in rows
    ])
    return Table(number, caption, header, caption_idx, header_idx, ids, rows, rendered)


def build_reconstruction_index(document):
    """Scan one original document. Never mix fragments from different uploads."""
    chunks = document["chunks"]
    lines = [(i, line.strip()) for i, chunk in enumerate(chunks)
             for line in (chunk.get("text") or "").splitlines() if line.strip()]
    tables, origins = [], {}
    for pos, (_, line) in enumerate(lines):
        match = _CAPTION.fullmatch(line)
        if not match or _LEADER.search(line):
            continue
        options = [t for step in (-1, 1)
                   if (t := _candidate(lines, pos, match[1], step)) is not None]
        if len(options) != 1:
            continue
        table = options[0]
        if any(not chunks[i].get("pages") for i in table.chunk_indices):
            continue
        first_pages = [min(chunks[i]["pages"]) for i in table.chunk_indices]
        if first_pages != sorted(first_pages):
            continue
        if any(min(chunks[b]["pages"]) > max(chunks[a]["pages"]) + 1
               for a, b in zip(table.chunk_indices, table.chunk_indices[1:])):
            continue
        for i in table.chunk_indices:
            origins[i] = (tuple(chunks[i]["pages"]), tuple(chunks[i].get("locations") or ()))
        tables.append(table)
    return ReconstructionIndex(document["document_id"], document["filename"],
                               tuple(tables), origins)


def append_reconstructed_evidence(retrieved_chunks, reconstruction_indexes, *,
                                  max_extra_chars=MAX_EXTRA_CHARS):
    """Return a fresh list with at most one supplemental source.

    chunk_index denotes a real anchor for compatibility. The full provenance
    is in chunk_indices, pages_by_chunk and row_origins. Locations cover
    contributing fragments, not individually inferred table cells.
    """
    final = list(retrieved_chunks)
    if max_extra_chars <= 0 or any(c.get("table_reconstructed") for c in final):
        return final
    selected = {}
    for chunk in final:
        uid = chunk["document_id"]
        index = reconstruction_indexes.get(uid)
        if index is None or index.document_id != uid or index.filename != chunk["filename"]:
            continue
        selected.setdefault(uid, []).append(chunk["chunk_index"])
    matches = []
    for uid, ranks in selected.items():
        index = reconstruction_indexes[uid]
        for table in index.tables:
            anchors = [i for i in ranks if i in table.chunk_indices]
            if anchors and not set(table.chunk_indices).issubset(ranks):
                matches.append((index, table, anchors[0]))
    if len(matches) != 1:
        return final
    index, table, anchor = matches[0]
    if len(table.text) > max_extra_chars:
        return final
    pages = {i: list(index.origins[i][0]) for i in table.chunk_indices}
    locations = [deepcopy(loc) for i in table.chunk_indices for loc in index.origins[i][1]]
    final.append({
        "document_id": index.document_id,
        "filename": index.filename,
        "chunk_index": anchor,
        "chunk_indices": list(table.chunk_indices),
        "text": table.text,
        "pages": sorted({page for group in pages.values() for page in group}),
        "pages_by_chunk": pages,
        "locations": locations,
        "rerank_score": None,
        "table_number": table.number,
        "table_anchor_index": anchor,
        "table_reconstructed": True,
        "table_caption_index": table.caption_index,
        "table_header_index": table.header_index,
        "row_origins": [{"label": r.label, "chunk_indices": list(r.chunk_indices)}
                        for r in table.rows],
    })
    return final


def _self_test():
    def build(lines, uid="doc"):
        return build_reconstruction_index({
            "document_id": uid, "filename": "test.pdf",
            "chunks": [{"text": line, "pages": [1], "locations": []} for line in lines],
        })

    caption = "Table X. Counts"
    header = "Region First Second"
    data = ["North.... 10 20 South....", "30 40 West.... 50 60"]
    lines = [header, *data, caption]
    index = build(lines)
    assert len(index.tables) == 1
    assert index.tables[0].rows[1].chunk_indices == (1, 2)
    assert build(["Table 2.1: Counts", header, *data]).tables
    assert not build([header, data[0], caption]).tables
    assert not build([header, *data, "Table X. Counts .... 8"]).tables
    assert not build([header, *data, caption, header, *data]).tables
    assert not build([header, *data, "Other.... 1 2 3", caption]).tables
    top = [{"document_id": "doc", "filename": "test.pdf", "chunk_index": i}
           for i in (3, 4, 5, 6, 7)]
    indexes = {"doc": index}
    result = append_reconstructed_evidence(top, indexes)
    assert len(top) == 5 and len(result) == 6 and result[:5] == top
    assert result[-1]["chunk_indices"] == [0, 1, 2, 3]
    assert append_reconstructed_evidence(result, indexes) == result
    assert append_reconstructed_evidence(top, indexes, max_extra_chars=1) == top
    assert append_reconstructed_evidence(top, {"doc": build(lines, "other")}) == top
    complete = [dict(top[0], chunk_index=i) for i in range(5)]
    assert append_reconstructed_evidence(complete, indexes) == complete
    print("Table reconstruction self-test passed.")


if __name__ == "__main__":
    _self_test()
