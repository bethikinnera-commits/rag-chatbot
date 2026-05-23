import fitz
import pytesseract
from PIL import Image
import io

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)

    documents = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        text = page.get_text()

        # OCR if page empty
        if len(text.strip()) < 50:
            pix = page.get_pixmap()
            img = Image.open(io.BytesIO(pix.tobytes()))
            text = pytesseract.image_to_string(img)

        documents.append({
            "text": text,
            "page": page_num + 1,
            "source": pdf_path.split("/")[-1]
        })

    return documents