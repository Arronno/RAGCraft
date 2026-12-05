import pymupdf


def extract_text(filename):
    with pymupdf.open(filename) as doc:
        text = chr(12).join([page.get_text() for page in doc])
    return text
