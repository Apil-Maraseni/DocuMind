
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

    def tokenize_words(text):
        return re.findall(r"\w+", text.lower())

    def get_segment_locations(block, segment, start_index=0):

        words = block.get("words", [])

        # Flatten extracted PDF words into searchable tokens
        word_tokens = []

        for word in words:
            tokens = tokenize_words(word["text"])

            for token in tokens:
                word_tokens.append({
                    "token": token,
                    "bbox": word["bbox"],
                    "line": word.get("line", 0)
                })

        segment_tokens = tokenize_words(segment)

        if not segment_tokens or not word_tokens:
            return [{
                "page": block["page"],
                "bbox": list(block["bbox"])
            }], start_index

        # Find the segment inside the original block
        match_start = None

        for i in range(start_index, len(word_tokens) - len(segment_tokens) + 1):

            candidate = [
                item["token"]
                for item in word_tokens[i:i + len(segment_tokens)]
            ]

            if candidate == segment_tokens:
                match_start = i
                break
        print("\n--- HIGHLIGHT DEBUG ---")
        print("SEGMENT:", segment[:200])
        print("PDF WORDS:", [w["text"] for w in words[:40]])
        print("MATCH FOUND:", match_start is not None)
        # Fallback when text normalization prevents exact matching
        if match_start is None:
            return [{
                "page": block["page"],
                "bbox": list(block["bbox"])
            }], start_index

        matched_words = word_tokens[
            match_start:match_start + len(segment_tokens)
        ]

        # Group matched words by their original PDF line
        line_groups = {}

        for word in matched_words:

            line = word["line"]
            bbox = word["bbox"]

            if line not in line_groups:
                line_groups[line] = list(bbox)

            else:
                existing = line_groups[line]

                existing[0] = min(existing[0], bbox[0])
                existing[1] = min(existing[1], bbox[1])
                existing[2] = max(existing[2], bbox[2])
                existing[3] = max(existing[3], bbox[3])

        locations = [
            {
                "page": block["page"],
                "bbox": bbox
            }
            for bbox in line_groups.values()
        ]

        return locations, match_start + len(segment_tokens)

    def save_chunk(text, page_numbers, locations):

        text = text.strip()

        if text:
            chunks.append({
                "text": text,
                "pages": sorted(set(page_numbers)),
                "locations": locations.copy()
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
                    "page": block["page"],
                    "bbox": block["bbox"],
                    "words": block.get("words", [])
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
        current_locations = []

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

                locations, _ = get_segment_locations(
                    block,
                    block_text
                )

                current_locations.extend(locations)

            else:

                if current_text:

                    save_chunk(
                        heading_prefix + current_text,
                        current_pages,
                        current_locations
                    )

                # Split an oversized block
                if count_tokens(block_text) > capacity:

                    pieces = split_long_text(
                        block_text,
                        capacity
                    )

                    word_cursor = 0

                    for i, piece in enumerate(pieces):

                        locations, word_cursor = get_segment_locations(
                            block,
                            piece,
                            word_cursor
                        )

                        if i < len(pieces) - 1:

                            save_chunk(
                                heading_prefix + piece,
                                [page_number],
                                locations
                            )

                        else:

                            current_text = piece
                            current_pages = [page_number]
                            current_locations = locations

                else:

                    locations, _ = get_segment_locations(
                        block,
                        block_text
                    )

                    current_text = block_text
                    current_pages = [page_number]
                    current_locations = locations

        if current_text:

            save_chunk(
                heading_prefix + current_text,
                current_pages,
                current_locations
            )

    return chunks
