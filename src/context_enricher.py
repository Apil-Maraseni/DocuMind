import re
import logging


# ============================================================
# CONFIGURATION
# ============================================================

MAX_HEADING_LENGTH = 150

# Match numbered headings such as:
# 4.5 Random Forest
# 4.5.4 Ensemble Prediction
# 4.6.3 Regularization and Shrinkage

HEADING_PATTERN = re.compile(
    r"(\d+(?:\.\d+)+)\s+([A-Z].*)"
)

# Detect table-of-contents dot leaders.

DOT_LEADER_PATTERN = re.compile(
    r"(?:\.\s*){3,}"
)


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("uvicorn.error")


# ============================================================
# HEADING DETECTION
# ============================================================

def extract_heading(text):
    """
    Extract a numbered section heading from the first
    line of a document chunk.

    Examples:
        4.5 Random Forest
        4.5.4 Ensemble Prediction
        4.6 XGBoost

    Level-one headings are excluded to reduce incorrect
    detection of table-of-contents entries.

    Returns:
        dict: Heading information when detected.
        None: When no valid heading is present.
    """

    if not isinstance(text, str) or not text.strip():
        return None

    first_line = text.strip().splitlines()[0].strip()

    # Avoid unusually long headings.

    if len(first_line) > MAX_HEADING_LENGTH:
        return None

    # Ignore table-of-contents entries with dot leaders.

    if DOT_LEADER_PATTERN.search(first_line):
        return None

    match = HEADING_PATTERN.fullmatch(first_line)

    if not match:
        return None

    section_number = match.group(1)

    title = match.group(2).strip()

    return {

        "number": section_number,

        "title": title,

        "heading": first_line,

        "level": len(section_number.split("."))
    }


# ============================================================
# SECTION INDEX CONSTRUCTION
# ============================================================

def build_section_index(chunks):
    """
    Construct a lookup of numbered document sections.

    Each section number is associated with its heading
    and first occurrence in the document.

    Repeated identical headings are allowed.

    Section numbers associated with conflicting headings
    are excluded to prevent ambiguous enrichment.

    Args:
        chunks: All original chunks belonging to one document.

    Returns:
        tuple:
            section_index
            ambiguous_sections
    """

    heading_candidates = {}

    for index, chunk in enumerate(chunks):

        heading = extract_heading(
            chunk.get("text", "")
        )

        if heading is None:
            continue

        section_number = heading["number"]

        heading_text = heading["heading"]

        if section_number not in heading_candidates:

            heading_candidates[section_number] = {}

        # Preserve the first occurrence of each heading.

        if heading_text not in heading_candidates[section_number]:

            heading_candidates[
                section_number
            ][heading_text] = index

    section_index = {}

    ambiguous_sections = {}

    for section_number, candidates in (
        heading_candidates.items()
    ):

        # Ignore conflicting section headings.

        if len(candidates) != 1:

            ambiguous_sections[section_number] = list(
                candidates.keys()
            )

            continue

        heading_text, first_chunk = next(
            iter(candidates.items())
        )

        section_index[section_number] = {

            "heading": heading_text,

            "first_chunk": first_chunk
        }

    logger.debug(
        "Section index constructed: %d sections, "
        "%d ambiguous sections.",
        len(section_index),
        len(ambiguous_sections)
    )

    return section_index, ambiguous_sections


# ============================================================
# PARENT SECTION RESOLUTION
# ============================================================

def get_parent_headings(
    heading,
    section_index,
    chunk_index
):
    """
    Recover available parent headings using the numerical
    hierarchy of the current section.

    Examples:
        4.5.4 -> 4.5
        4.6.3 -> 4.6
        3.2.1.4 -> 3.2 and 3.2.1

    Only headings appearing earlier in the same document
    are considered valid parents.

    Args:
        heading: Heading information from extract_heading().
        section_index: Section lookup for the document.
        chunk_index: Original position of the current chunk.

    Returns:
        list[str]: Available parent headings in hierarchical
                   order.
    """

    if heading is None:
        return []

    parts = heading["number"].split(".")

    parent_headings = []

    # Skip level-one headings.

    for level in range(2, len(parts)):

        parent_number = ".".join(
            parts[:level]
        )

        parent = section_index.get(
            parent_number
        )

        if parent is None:
            continue

        # A parent must occur before its child.

        if parent["first_chunk"] >= chunk_index:
            continue

        parent_headings.append(
            parent["heading"]
        )

    return parent_headings


# ============================================================
# DOCUMENT CONTEXT INDEX
# ============================================================

def build_context_index(chunks):
    """
    Build contextual metadata for every chunk in a document.

    This function should be called once when a document
    is uploaded or restored during application startup.

    Original chunk contents remain unchanged.

    Args:
        chunks: Original document chunks.

    Returns:
        dict: Context metadata indexed by chunk position.
    """

    section_index, ambiguous_sections = (
        build_section_index(chunks)
    )

    context_index = {}

    enriched_count = 0

    for chunk_index, chunk in enumerate(chunks):

        original_text = chunk.get("text", "")

        heading = extract_heading(
            original_text
        )

        parent_headings = get_parent_headings(

            heading,

            section_index,

            chunk_index
        )

        if parent_headings:

            enriched_count += 1

        context_index[chunk_index] = {

            "heading": (
                heading["heading"]
                if heading else None
            ),

            "section_number": (
                heading["number"]
                if heading else None
            ),

            "parent_headings": parent_headings,

            "enriched": bool(parent_headings)
        }

    logger.info(
        "Context index built: %d/%d chunks enriched, "
        "%d ambiguous sections.",
        enriched_count,
        len(chunks),
        len(ambiguous_sections)
    )

    return context_index


# ============================================================
# SINGLE CHUNK ENRICHMENT
# ============================================================

def enrich_chunk_text(
    original_text,
    parent_headings
):
    """
    Prepend available parent headings to the original text.

    The original text is preserved when no parent heading
    can be resolved.
    """

    if not original_text:
        return original_text

    if not parent_headings:
        return original_text

    prefix = "\n".join(parent_headings)

    return prefix + "\n" + original_text


# ============================================================
# SINGLE CANDIDATE ENRICHMENT
# ============================================================

def enrich_candidate(
    candidate,
    context_index
):
    """
    Enrich one retrieved candidate using its original
    chunk index.

    A copy is returned so the original candidate and stored
    document chunks remain unchanged.

    Page numbers, highlighting coordinates, retrieval scores
    and document identifiers are preserved.
    """

    chunk_index = int(
        candidate["chunk_index"]
    )

    metadata = context_index.get(
        chunk_index,
        {}
    )

    parent_headings = metadata.get(
        "parent_headings",
        []
    )

    # Preserve the original text even if this function
    # is accidentally called more than once.

    original_text = candidate.get(
        "original_text",
        candidate["text"]
    )

    enriched_text = enrich_chunk_text(

        original_text,

        parent_headings
    )

    enriched_candidate = candidate.copy()

    enriched_candidate["original_text"] = (
        original_text
    )

    enriched_candidate["text"] = (
        enriched_text
    )

    enriched_candidate["parent_headings"] = list(
        parent_headings
    )

    enriched_candidate["section_heading"] = (
        metadata.get("heading")
    )

    enriched_candidate["section_number"] = (
        metadata.get("section_number")
    )

    enriched_candidate["context_enriched"] = bool(
        parent_headings
    )

    return enriched_candidate


# ============================================================
# MULTI-DOCUMENT CANDIDATE ENRICHMENT
# ============================================================

def enrich_candidates(
    candidates,
    context_indexes
):
    """
    Enrich retrieved candidates across one or more documents.

    Each document uses its own independent context index.
    This prevents headings from one document from being
    incorrectly assigned to another document.

    Args:
        candidates:
            Candidate chunks returned by hybrid retrieval.

        context_indexes:
            Dictionary mapping document IDs to their
            corresponding context indexes.

    Returns:
        list[dict]: Enriched candidate copies.
    """

    if not candidates:
        return []

    enriched_candidates = []

    enriched_count = 0

    missing_indexes = set()

    for candidate in candidates:

        document_id = candidate["document_id"]

        context_index = context_indexes.get(
            document_id
        )

        # Preserve original candidate content if contextual
        # metadata is unavailable.

        if context_index is None:

            missing_indexes.add(document_id)

            context_index = {}

        enriched_candidate = enrich_candidate(

            candidate,

            context_index
        )

        if enriched_candidate["context_enriched"]:

            enriched_count += 1

        enriched_candidates.append(
            enriched_candidate
        )

    if missing_indexes:

        logger.warning(
            "Context indexes unavailable for %d document(s). "
            "Original text retained.",
            len(missing_indexes)
        )

    logger.info(
        "Contextual enrichment: %d/%d candidates enriched.",
        enriched_count,
        len(candidates)
    )

    return enriched_candidates


# ============================================================
# CONTEXT INDEX STATISTICS
# ============================================================

def get_context_statistics(context_index):
    """
    Return statistics describing contextual enrichment
    coverage for a document.
    """

    total_chunks = len(context_index)

    detected_headings = sum(

        metadata.get("heading") is not None

        for metadata in context_index.values()
    )

    enriched_chunks = sum(

        bool(metadata.get("enriched"))

        for metadata in context_index.values()
    )

    coverage = (

        enriched_chunks / total_chunks * 100

        if total_chunks else 0.0
    )

    return {

        "total_chunks": total_chunks,

        "chunks_with_headings": detected_headings,

        "enriched_chunks": enriched_chunks,

        "unchanged_chunks": (
            total_chunks - enriched_chunks
        ),

        "enrichment_coverage_percent": round(
            coverage,
            2
        )
    }