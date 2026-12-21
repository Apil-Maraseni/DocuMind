
import pymupdf
import re


def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(document):

        raw_blocks = page.get_text("blocks")
        dict_blocks = page.get_text("dict")["blocks"]
        raw_words = page.get_text("words")

        text_blocks = [
            block for block in raw_blocks
            if len(block) > 6 and block[6] == 0
        ]

        formatting_blocks = [
            block for block in dict_blocks
            if block["type"] == 0
        ]

        page_blocks = []
        structured_blocks = []

        for i, block in enumerate(text_blocks):

            block_text = normalize_text(block[4])

            if not block_text:
                continue

            if re.fullmatch(r"\d+|[ivxlcdm]+", block_text.lower()):
                continue

            page_blocks.append(block_text)

            metadata = (
                formatting_blocks[i]
                if i < len(formatting_blocks)
                else {}
            )

            spans = [
                span
                for line in metadata.get("lines", [])
                for span in line.get("spans", [])
            ]

            font_sizes = [
                span["size"] for span in spans
            ]

            font_names = list({
                span["font"] for span in spans
            })

            is_bold = any(
                span["flags"] & 16
                for span in spans
            )

            # Extract words belonging to this text block
            x0, y0, x1, y1 = block[:4]

            block_words = [
                {
                    "text": word[4],
                    "bbox": list(word[:4]),
                    "line": word[6]
                }
                for word in raw_words
                if (
                    word[5] == block[5]
                    and word[0] >= x0 - 1
                    and word[1] >= y0 - 1
                    and word[2] <= x1 + 1
                    and word[3] <= y1 + 1
                )
            ]

            structured_blocks.append({

                "text": block_text,

                "page": page_number + 1,

                "bbox": block[:4],

                "words": block_words,

                "font_size": max(font_sizes, default=0),

                "font_names": font_names,

                "is_bold": is_bold,

                "is_heading": (
                    is_bold
                    and bool(re.fullmatch(
                        r"\d+(?:\.\d+)*\s+[A-Z][A-Za-z0-9\s,&()/\-]*",
                        block_text.strip()
                    ))
                )

            })

        page_text = "\n\n".join(page_blocks)

        extracted_pages.append({

            "page": page_number + 1,

            "text": page_text,

            "blocks": page_blocks,

            "structured_blocks": structured_blocks

        })

    document.close()

    return extracted_pages


def normalize_text(text):

    text = re.sub(
        r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])",
        "",
        text
    )

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(
        r"(?<!\n)\n(?!\n)(?!\s*[•▪◦])",
        " ",
        text
    )

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
