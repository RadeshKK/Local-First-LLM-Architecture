from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional

from pypdf import PdfReader


@dataclass
class Document:
    id: str
    title: str
    content: str
    metadata: Dict[str, str]


class DataSource:
    def iter_documents(self) -> Iterator[Document]:
        raise NotImplementedError


class PdfFolderDataSource(DataSource):
    """
    DataSource backed by a folder of PDF files (e.g. all your subject textbooks).
    One Document per PDF, with all pages concatenated.
    """

    def __init__(self, root: str | Path, *, glob: str = "*.pdf") -> None:
        self.root = Path(root)
        self.glob = glob

    def iter_documents(self) -> Iterator[Document]:
        for path in sorted(self.root.rglob(self.glob)):
            if not path.is_file():
                continue
            text = extract_pdf_text(path)
            if not text.strip():
                continue
            yield Document(
                id=str(path.resolve()),
                title=path.stem,
                content=text,
                metadata={"path": str(path)},
            )


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    pieces: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        if t:
            pieces.append(t)
    return "\n\n".join(pieces)


# Backward-compat for older imports
_extract_pdf_text = extract_pdf_text

