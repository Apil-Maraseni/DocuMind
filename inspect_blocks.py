from src.pdf_loader import extract_text_from_pdf

pdf_path = "data/documents/sample.pdf"

pages = extract_text_from_pdf(pdf_path)

for page in pages:

    if page["page"] in [41, 42]:

        print(f"\n========== PAGE {page['page']} ==========")

        for i, block in enumerate(page["blocks"]):

            print(f"\nBlock {i + 1}:")
            print(block)