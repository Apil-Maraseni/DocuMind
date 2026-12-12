
def chunk_pages(pages, tokenizer, chunk_size=200, overlap=40):

    chunks = []

    separator_tokens = tokenizer.encode(
        "\n\n",
        add_special_tokens=False
    )

    for page in pages:

        page_number = page["page"]
        blocks = page["blocks"]

        current_tokens = []

        def save_chunk(tokens):

            if not tokens:
                return

            text = tokenizer.decode(
                tokens,
                skip_special_tokens=True
            ).strip()

            if text:
                chunks.append({
                    "text": text,
                    "pages": [page_number]
                })

        for block in blocks:

            block_tokens = tokenizer.encode(
                block,
                add_special_tokens=False
            )

            if not block_tokens:
                continue

            # Handle unusually long blocks
            if len(block_tokens) > chunk_size:

                start = 0

                # Preserve a short preceding heading
                if current_tokens and len(current_tokens) <= 40:

                    prefix = current_tokens + separator_tokens

                    first_capacity = chunk_size - len(prefix)

                    if first_capacity > 0:

                        save_chunk(
                            prefix + block_tokens[:first_capacity]
                        )

                        start = max(0, first_capacity - overlap)

                    else:
                        save_chunk(current_tokens)

                else:
                    save_chunk(current_tokens)

                current_tokens = []

                # Split the remaining long block with overlap
                while start < len(block_tokens):

                    end = min(
                        start + chunk_size,
                        len(block_tokens)
                    )

                    save_chunk(block_tokens[start:end])

                    if end == len(block_tokens):
                        break

                    start += chunk_size - overlap

                continue

            candidate = (
                current_tokens
                + (separator_tokens if current_tokens else [])
                + block_tokens
            )

            # Add block if it fits
            if len(candidate) <= chunk_size:

                current_tokens = candidate

            else:

                save_chunk(current_tokens)

                # Carry previous context forward
                previous_overlap = (
                    current_tokens[-overlap:] if overlap else []
                )

                if (
                    len(previous_overlap)
                    + len(separator_tokens)
                    + len(block_tokens)
                    <= chunk_size
                ):

                    current_tokens = (
                        previous_overlap
                        + separator_tokens
                        + block_tokens
                    )

                else:

                    current_tokens = block_tokens

        # Save remaining content from the page
        save_chunk(current_tokens)

    return chunks
