from pathlib import Path
import fitz


class PDFLoader:
    """
    Load PDF and extract raw text.
    """

    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)

    def extract_text(self):
        document = fitz.open(self.pdf_path)

        pages = []
        total_words = 0
        total_characters = 0

        for page in document:
            text = page.get_text()

            pages.append(text)

            total_words += len(text.split())
            total_characters += len(text)

        document.close()

        return {
            "text": "\n".join(pages),
            "pages": len(pages),
            "words": total_words,
            "characters": total_characters
        }