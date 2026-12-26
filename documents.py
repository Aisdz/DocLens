"""Extract searchable windows and preserve physical PDF page numbers."""
from pathlib import Path
import hashlib
import json
import re
import unicodedata
import pandas as pd
import pypdfium2 as pdfium

CACHE = Path(".cache")
CACHE.mkdir(exist_ok=True)


def file_id(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pdf(path):
    """Cache plain text by PDF content. A new edition creates a separate cache."""
    key = file_id(path)
    cache = CACHE / f"{key}-pdfium.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf8"))
    pages = []
    with pdfium.PdfDocument(str(path)) as pdf:
        for i in range(len(pdf)):
            page = pdf[i]
            text_page = page.get_textpage()
            pages.append(text_page.get_text_bounded().replace("\r\n", "\n"))
            text_page.close()
            page.close()
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf8")
    tmp.replace(cache)
    return pages


def clean_page(raw):
    """Keep prose, formula symbols and code. Repair line wraps before tokenization."""
    text = unicodedata.normalize("NFKC", raw).replace("\u00ad", "").replace("\x02", "")
    text = re.sub(r"(?<=[a-z])[-‐‑]\s*\n\s*(?=[a-z])", "", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and re.match(r"^(?:\d+\s+(?:chapter |appendix |table of contents)|(?:\d+\.)+\s+.*\s+\d+$|TABLE OF CONTENTS \d+$)", lines[0], re.I):
        lines.pop(0)
    if lines and re.fullmatch(r"(?:\d+\s+Jennifer Walinga|Introduction to Psychology\s+\d+|\d+)", lines[-1]):
        lines.pop()
    text = re.sub(r"(?:\.\s*){5,}", " ", " ".join(lines))
    return re.sub(r"\s+", " ", text).strip()


def make_windows(books, size=128, overlap=24):
    """A passage never crosses a page. Skip covers and nearly empty fragments."""
    if not 0 <= overlap < size or size < 24:
        raise ValueError("Need size >= 24 and 0 <= overlap < size")
    records = []
    for book, pages in books.items():
        for page, raw in enumerate(pages, 1):
            words = clean_page(raw).split()
            for start in range(0, len(words), size - overlap):
                part = words[start:start + size]
                if len(part) >= 20:
                    records.append((book, page, start, " ".join(part)))
                if start + size >= len(words):
                    break
    if not records:
        raise ValueError("No searchable passages. Check for scanned pages or missing text.")
    return pd.DataFrame(records, columns=["book", "page", "start", "text"])


def read_benchmark(source, books):
    """Audit reference pages before looking at rankings. Never search the anchors."""
    topics = pd.read_csv(source, sep="|", keep_default_na=False)
    if topics.topic.duplicated().any():
        raise ValueError("Duplicate topic")
    rows = []
    for r in topics.itertuples(index=False):
        page = clean_page(books[r.book][r.page - 1])
        if r.anchor.lower() not in page.lower():
            raise ValueError(f"Check the edition and evidence for {r.topic} on PDF page {r.page}.")
        for style in ("direct", "paraphrase", "scenario"):
            rows.append((r.topic, r.book, r.page, style, getattr(r, style)))
    questions = pd.DataFrame(rows, columns=["topic", "book", "page", "style", "question"])
    if questions.question.duplicated().any() or questions.question.str.len().min() < 10:
        raise ValueError("Check for repeated or missing prompts")
    return questions
