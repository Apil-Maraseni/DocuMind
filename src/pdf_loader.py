import pymupdf

def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(document):

        raw_blocks = page.get_text("blocks")

        page_blocks = []

        for block in raw_blocks:

            block_text = normalize_text(block[4])

            if not block_text:
                continue

            # Remove standalone page numbers
            if re.fullmatch(r"\d+|[ivxlcdm]+", block_text.lower()):
                continue

            page_blocks.append(block_text)

        # Keep the existing text field for compatibility
        page_text = "\n\n".join(page_blocks)

        extracted_pages.append({
            "page": page_number + 1,
            "text": page_text,
            "blocks": page_blocks
        })

    document.close()

    return extracted_pages


import re


def normalize_text(text):

    # 1. Repair words split across lines by PDF hyphenation
    text = re.sub(
        r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])",
        "",
        text
    )

    # 2. Normalize Windows and Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Preserve paragraph breaks, but join ordinary wrapped lines
    text = re.sub(
        r"(?<!\n)\n(?!\n)(?!\s*[•▪◦])",
        " ",
        text
    )

    # 4. Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # 5. Limit excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

