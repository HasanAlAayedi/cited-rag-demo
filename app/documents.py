"""Turn an uploaded file into text passages that remember their page and heading."""
import io
import re
import zipfile
from dataclasses import dataclass

from . import config

CHUNK_CHARS = 800
SUPPORTED = (".pdf", ".docx", ".md", ".txt")
MAX_UNZIPPED = 40 * 1024 * 1024


class DocumentError(ValueError):
    """A problem with a file that is safe to show to the visitor."""


@dataclass
class Passage:
    text: str
    page: int | None
    heading: str


def read_blocks(filename: str, data: bytes):
    """Yield (page, is_heading, text) for each block in the file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        yield from _pdf(data)
    elif name.endswith(".docx"):
        yield from _docx(data)
    elif name.endswith((".md", ".txt")):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        yield from _text(text, None, markdown=name.endswith(".md"))
    else:
        raise DocumentError("That file type isn't supported. Use PDF, DOCX, MD or TXT.")


def _pdf(data):
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("That PDF is password-protected. Remove the password and try again.")
        pages = len(reader.pages)
        if pages > config.MAX_PAGES:
            raise DocumentError(f"That PDF has {pages} pages. This demo accepts up to {config.MAX_PAGES}.")
        texts = [page.extract_text() or "" for page in reader.pages]
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("That PDF couldn't be read. It may be damaged.") from exc
    for number, text in enumerate(texts, 1):
        body = []
        lines = [line.strip() for line in text.split("\n")]
        for line, after in zip(lines, lines[1:] + [""]):
            if _looks_like_heading(line, after):
                if body:
                    yield number, False, "\n".join(body)
                    body = []
                yield number, True, line
            elif line:
                body.append(line)
        if body:
            yield number, False, "\n".join(body)


def _looks_like_heading(line, after):
    """PDFs don't mark headings: look for a short, unpunctuated line above a full line of text."""
    return bool(
        line and len(line) <= 60 and len(line.split()) <= 8 and line[0].isupper()
        and line[-1] not in ".,;:!?-" and len(after) > 60 and after[0].isupper()
    )


def _docx(data):
    import docx

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_UNZIPPED:
                raise DocumentError("That Word file is too large once unpacked.")
        document = docx.Document(io.BytesIO(data))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("That Word file couldn't be read. It may be damaged.") from exc
    for item in document.iter_inner_content():
        if hasattr(item, "rows"):
            for row in item.rows:
                line = " | ".join(cell.text.strip() for cell in row.cells)
                if line.strip(" |"):
                    yield None, False, line
        elif item.text.strip():
            yield None, item.style.name.startswith(("Heading", "Title")), item.text.strip()


def _text(text, page, markdown):
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        while markdown and lines and lines[0].startswith("#"):
            yield page, True, lines.pop(0).lstrip("# ").strip()
        body = "\n".join(line.strip() for line in lines).strip()
        if body:
            yield page, False, body


def split(text: str, limit: int = CHUNK_CHARS):
    """Split long text on sentence ends, then on words if a sentence is huge."""
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current)
            # Repeat a short last sentence so an idea isn't cut in half.
            tail = re.split(r"(?<=[.!?])\s+", current)[-1]
            current = tail if len(tail) < 160 else ""
        current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def make_passages(filename: str, data: bytes) -> list[Passage]:
    passages: list[Passage] = []
    heading, page, buffer = "", None, ""

    def flush():
        nonlocal buffer
        passages.extend(Passage(part, page, heading) for part in split(buffer))
        buffer = ""

    for block_page, is_heading, text in read_blocks(filename, data):
        if is_heading or block_page != page or len(buffer) + len(text) > CHUNK_CHARS:
            flush()
        page = block_page
        if is_heading:
            heading = text[:120]
        else:
            buffer = f"{buffer}\n{text}".strip()
        if len(passages) > config.MAX_CHUNKS:
            raise DocumentError("That document is too long for this demo. Try a shorter one.")
    flush()
    if not passages:
        raise DocumentError("No text was found in that file. Scanned pages need OCR, which this demo doesn't do.")
    if len(passages) > config.MAX_CHUNKS:
        raise DocumentError("That document is too long for this demo. Try a shorter one.")
    return passages
