
import pymupdf


def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)  #Loads the PDF and provides access to its pages.

    extracted_pages = []

    for page_number, page in enumerate(document):   #enumerate() gives us both the page index and the page object.

        text = page.get_text("text")   #Extracts the textual content of that page.

        extracted_pages.append({         #Preserving metadata
            "page": page_number + 1,
            "text": text
        })

    document.close()

    return extracted_pages
