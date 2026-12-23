"""Load PDF, Word and text files into chunks that remember where they came from.

Every chunk carries metadata {"source": file name, "loc": "p. 3" / "para 12" /
"table 1 row 2" / "lines 1-40"}, so answers can cite the exact place.
"""
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMPTY_PAGE_CHARS = 25      # a PDF page with fewer letters/digits than this may be a scan
TXT_BLOCK_LINES = 40       # text files are cut into blocks of this many lines
SUPPORTED = [".pdf", ".docx", ".doc", ".txt", ".md"]


class FileProblem(Exception):
    """The file can't be used. The message is safe to show to users."""


@dataclass
class ProcessResult:
    chunks: list = field(default_factory=list)      # Documents for the vector store
    units: list = field(default_factory=list)       # whole pages/paragraphs, for briefs and quote checks
    no_text: dict = field(default_factory=dict)     # file -> list of pages with little or no text (scanned or blank)
    failures: dict = field(default_factory=dict)    # file -> error message


def _letters(text):
    return len(re.findall(r"[A-Za-z0-9\u00C0-\uFFFF]", text or ""))


def _read_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise FileProblem("it is protected with a password")
    units = []
    for i, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        units.append(("p. %d" % i, text))
    return units


def _read_docx(path):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    document = docx.Document(path)
    units, para_no, table_no = [], 0, 0
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(child, document).text.strip()
            if text:
                para_no += 1
                units.append(("para %d" % para_no, text))
        elif tag == "tbl":
            table_no += 1
            for r, row in enumerate(Table(child, document).rows, 1):
                cells, seen = [], set()
                for cell in row.cells:           # merged cells repeat; keep one copy
                    if id(cell._tc) not in seen:
                        seen.add(id(cell._tc))
                        cells.append(cell.text.strip())
                if any(cells):
                    units.append(("table %d row %d" % (table_no, r), " | ".join(cells)))
    return units


def _read_doc(path):
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        raise FileProblem("old .doc format: save it as .docx or PDF and upload again")
    with tempfile.TemporaryDirectory() as out_dir:
        subprocess.run([office, "--headless", "--convert-to", "docx", "--outdir", out_dir, path],
                       capture_output=True, check=True, timeout=120)
        converted = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".docx")
        if not os.path.exists(converted):
            raise FileProblem("this .doc file could not be converted")
        return _read_docx(converted)


def _decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")      # older Windows programs


def _read_text(path):
    with open(path, "rb") as fh:
        lines = _decode(fh.read()).splitlines()
    units = []
    for start in range(0, len(lines), TXT_BLOCK_LINES):
        block = lines[start:start + TXT_BLOCK_LINES]
        units.append(("lines %d-%d" % (start + 1, start + len(block)), "\n".join(block)))
    return units


def _unique(names):
    """Two uploads can have the same name. The second becomes "report (2).pdf"."""
    used, result = set(), []
    for name in names:
        stem, ext = os.path.splitext(name)
        unique, number = name, 2
        while unique in used:
            unique, number = "%s (%d)%s" % (stem, number, ext), number + 1
        used.add(unique)
        result.append(unique)
    return result


READERS = {".pdf": _read_pdf, ".docx": _read_docx, ".doc": _read_doc, ".txt": _read_text, ".md": _read_text}


class DocumentProcessor:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len)

    def get_supported_formats(self):
        return list(SUPPORTED)

    def process_documents(self, file_paths, display_names=None):
        """Read files and return a ProcessResult.

        display_names: optional list of the names to cite (e.g. the uploaded file
        names), in the same order as file_paths. Defaults to the base file name.
        """
        result = ProcessResult()
        names = _unique(display_names or [os.path.basename(p) for p in file_paths])
        for path, name in zip(file_paths, names):
            ext = os.path.splitext(name)[1].lower() or os.path.splitext(path)[1].lower()
            reader = READERS.get(ext)
            if reader is None:
                result.failures[name] = "unsupported file type %s" % (ext or "(none)")
                continue
            try:
                units = reader(path)
            except FileProblem as exc:
                result.failures[name] = str(exc)
                continue
            except Exception as exc:         # damaged files make the readers fail in many ways
                print("Could not read a %s file: %s" % (ext, exc.__class__.__name__))
                result.failures[name] = "it may be damaged"
                continue
            for loc, text in units:
                if ext == ".pdf" and _letters(text) < EMPTY_PAGE_CHARS:
                    result.no_text.setdefault(name, []).append(loc)
                if not _letters(text):
                    continue
                meta = {"source": name, "loc": loc}
                result.units.append(Document(page_content=text, metadata=meta))
                for piece in self.text_splitter.split_text(text):
                    result.chunks.append(Document(page_content=piece, metadata=dict(meta)))
        return result

    def process_uploads(self, uploads):
        """Read uploaded files, given as a list of (file name, bytes)."""
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number, (name, data) in enumerate(uploads):
                path = os.path.join(folder, "%d%s" % (number, os.path.splitext(name)[1].lower()))
                with open(path, "wb") as fh:
                    fh.write(data)
                paths.append(path)
            return self.process_documents(paths, display_names=[name for name, _ in uploads])
