
def chunk_pages(pages, tokenizer, chunk_size=200, overlap=40):

    all_tokens = []
    token_page_mapping = []

    # Tokenize each page using the embedding model's tokenizer
    for page in pages:

        page_tokens = tokenizer.encode(
            page["text"],
            add_special_tokens=False
        )

        all_tokens.extend(page_tokens)

        token_page_mapping.extend(
            [page["page"]] * len(page_tokens)
        )

    chunks = []
    start = 0

    while start < len(all_tokens):

        end = min(start + chunk_size, len(all_tokens))

        chunk_tokens = all_tokens[start:end]

        # Convert token IDs back into readable text
        text = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True
        )

        source_pages = sorted(
            set(token_page_mapping[start:end])
        )

        chunks.append({
            "text": text,
            "pages": source_pages
        })

        if end == len(all_tokens):
            break

        start += chunk_size - overlap

    return chunks
