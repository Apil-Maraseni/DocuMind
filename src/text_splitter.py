
import tiktoken


def chunk_pages(pages, chunk_size=300, overlap=50):

    tokenizer = tiktoken.get_encoding("cl100k_base")

    # Combine page text while tracking token boundaries
    all_tokens = []
    token_page_mapping = []

    for page in pages:

        page_tokens = tokenizer.encode(page["text"])

        all_tokens.extend(page_tokens)

        token_page_mapping.extend(
            [page["page"]] * len(page_tokens)
        )

    chunks = []

    start = 0

    while start < len(all_tokens):

        end = min(start + chunk_size, len(all_tokens))

        chunk_tokens = all_tokens[start:end]

        chunk_text = tokenizer.decode(chunk_tokens)

        # Identify all source pages represented in this chunk
        source_pages = sorted(set(token_page_mapping[start:end]))

        chunks.append({
            "text": chunk_text,
            "pages": source_pages
        })

        if end == len(all_tokens):
            break

        start += chunk_size - overlap

    return chunks
