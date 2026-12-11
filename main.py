
from src.pdf_loader import extract_text_from_pdf

pdf_path = "data/documents/sample.pdf"

pages = extract_text_from_pdf(pdf_path)

print(f"Total pages extracted: {len(pages)}")

for page in pages[:3]:

    print(f"\n--- Page {page['page']} ---")
    print(page["text"][:500])
