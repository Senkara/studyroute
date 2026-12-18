import pymupdf


def read_pdf(pdf_path):
    sections = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, 1):

            text = page.get_text("text", sort=True).strip()

            if text:
                sections.append(
                    f"[Page {page_number}]\n{text}"
                )

    return "\n\n".join(sections)