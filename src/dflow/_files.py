"""Turn a cell into a file a model can look at: an image or a document.

A cell can hold a web address, a path to a file, a data URI or the file's bytes. Files are
checked when the jobs are built, so a missing one is reported before any model call, and read
only when their row is sent, so a large frame of photos is never all in memory at once
(except with batch on, where every row is sent together).
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic_ai import BinaryContent, DocumentUrl, ImageUrl

FileKind = Literal["image", "document"]
FILE_KINDS: tuple[str, ...] = get_args(FileKind)
"""The format specs that mean "send this cell as a file": `{photo:image}`, `{file:document}`."""

FileContent = ImageUrl | DocumentUrl | BinaryContent

_IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


@dataclass(frozen=True)
class Attachment:
    kind: FileKind
    identity: str
    """Text that changes when the file does; it stands in for the file in a job's key."""
    load: Callable[[], FileContent]

    @property
    def tag(self) -> str:
        """How the file is written in a job's key and in a preview."""
        return f"<{self.kind} {self.identity}>"


def open_file(cell: object, kind: FileKind) -> Attachment:
    """The file a cell refers to, or an error saying why it cannot be used."""
    match cell:
        case bytes() | bytearray():
            data = bytes(cell)
            content = BinaryContent(data=data, media_type=_media_type(data, kind))
            identity = f"bytes:{hashlib.sha256(data).hexdigest()}"
            return Attachment(kind, identity, lambda: content)
        case str() if cell.startswith(("http://", "https://")):
            url = ImageUrl(url=cell) if kind == "image" else DocumentUrl(url=cell)
            return Attachment(kind, cell, lambda: url)
        case str() if cell.startswith("data:"):
            return Attachment(kind, cell, lambda: BinaryContent.from_data_uri(cell))
        case str() | os.PathLike():
            return _on_disk(Path(cell), kind)
        case _:
            raise TypeError(
                f"{_a(kind)} cell must be a path, a URL or bytes, got {type(cell).__name__}"
            )


def _on_disk(path: Path, kind: FileKind) -> Attachment:
    try:
        stat = path.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f"{kind} file not found: {path}") from None
    # Size and modification time stand in for the content, so the file is not read twice.
    identity = f"file:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return Attachment(kind, identity, lambda: BinaryContent.from_path(path))


def _media_type(data: bytes, kind: FileKind) -> str:
    if kind == "document":
        if data.startswith(b"%PDF"):
            return "application/pdf"
        raise ValueError(
            "document bytes are not a PDF; for another kind of document, pass its file path"
        )
    for signature, media_type in _IMAGE_SIGNATURES:
        if data.startswith(signature):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("image bytes are not a PNG, JPEG, GIF or WebP image")


def _a(kind: FileKind) -> str:
    return "an image" if kind == "image" else "a document"
