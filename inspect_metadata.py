
from src.pdf_loader import extract_text_from_pdf

pages = extract_text_from_pdf("data/documents/sample.pdf")

for page in pages:

    if page["page"] in [41, 42]:

        print(f"\n========== PAGE {page['page']} ==========")

        for i, block in enumerate(page["structured_blocks"]):

            print(f"\nBlock {i + 1}")
            print("Text:", block["text"][:150])
            print("Font size:", block["font_size"])
            print("Bold:", block["is_bold"])
            print("Font:", block["font_names"])
