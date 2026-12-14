
import re


def chunk_pages(pages, tokenizer, chunk_size=200, overlap=40):

    chunks = []
    separator = "\n\n"

    def count_tokens(text):
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

    def save_chunk(text, page_numbers):

        text = text.strip()

        if text:
            chunks.append({
                "text": text,
                "pages": sorted(set(page_numbers))
            })

    def split_long_text(text, capacity):

        sentences = re.split(
            r'(?<=[.!?])\s+',
            text.strip()
        )

        pieces = []
        current = ""

        for sentence in sentences:

            if not sentence:
                continue

            candidate = (
                current + " " + sentence
                if current else sentence
            )

            if count_tokens(candidate) <= capacity:
                current = candidate

            else:

                if current:
                    pieces.append(current)

                # Handle a single oversized sentence
                if count_tokens(sentence) > capacity:

                    words = sentence.split()
                    word_group = ""

                    for word in words:

                        candidate = (
                            word_group + " " + word
                            if word_group else word
                        )

                        if count_tokens(candidate) <= capacity:
                            word_group = candidate

                        else:

                            if word_group:
                                pieces.append(word_group)

                            word_group = word

                    if word_group:
                        current = word_group

                    else:
                        current = ""

                else:
                    current = sentence

        if current:
            pieces.append(current)

        return pieces

    # Step 1: Organize blocks into sections
    sections = []

    current_section = {
        "heading": "",
        "blocks": []
    }

    for page in pages:

        for block in page["structured_blocks"]:

            if block["is_heading"]:

                if current_section["blocks"]:
                    sections.append(current_section)

                current_section = {
                    "heading": block["text"],
                    "blocks": []
                }

            else:

                current_section["blocks"].append({
                    "text": block["text"],
                    "page": block["page"]
                })

    if current_section["blocks"]:
        sections.append(current_section)

    # Step 2: Process each section
    for section in sections:

        heading = section["heading"]

        heading_prefix = (
            heading + separator
            if heading else ""
        )

        heading_tokens = count_tokens(heading_prefix)

        capacity = chunk_size - heading_tokens

        if capacity <= 0:
            capacity = chunk_size
            heading_prefix = ""

        current_text = ""
        current_pages = []

        for block in section["blocks"]:

            block_text = block["text"]
            page_number = block["page"]

            candidate = (
                current_text + separator + block_text
                if current_text else block_text
            )

            if count_tokens(candidate) <= capacity:

                current_text = candidate

                if page_number not in current_pages:
                    current_pages.append(page_number)

            else:

                if current_text:

                    save_chunk(
                        heading_prefix + current_text,
                        current_pages
                    )

                # Split an oversized block
                if count_tokens(block_text) > capacity:

                    pieces = split_long_text(
                        block_text,
                        capacity
                    )

                    for i, piece in enumerate(pieces):

                        if i < len(pieces) - 1:
                            save_chunk(
                                heading_prefix + piece,
                                [page_number]
                            )

                        else:
                            current_text = piece
                            current_pages = [page_number]

                else:

                    current_text = block_text
                    current_pages = [page_number]

        if current_text:

            save_chunk(
                heading_prefix + current_text,
                current_pages
            )

    return chunks
