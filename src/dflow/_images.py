"""Turn a cell into an image a model can look at.

A cell can hold a web address, a path to a file, a data URI or the image's bytes. Files are
checked when the jobs are built, so a missing one is reported before any model call, and read
only when their row is sent, so a large frame of photos is never all in memory at once.
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import BinaryContent, ImageUrl

ImageContent = ImageUrl | BinaryContent

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


@dataclass(frozen=True)
class Image:
    identity: str
    """Text that changes when the image does; it stands in for the image in the cache key."""
    load: Callable[[], ImageContent]


def open_image(cell: object) -> Image:
    """The image a cell refers to, or an error saying why it cannot be used."""
    match cell:
        case bytes() | bytearray():
            data = bytes(cell)
            content = BinaryContent(data=data, media_type=_media_type(data))
            return Image(f"bytes:{hashlib.sha256(data).hexdigest()}", lambda: content)
        case str() if cell.startswith(("http://", "https://")):
            return Image(cell, lambda: ImageUrl(url=cell))
        case str() if cell.startswith("data:"):
            return Image(cell, lambda: BinaryContent.from_data_uri(cell))
        case str() | os.PathLike():
            return _file(Path(cell))
        case _:
            raise TypeError(
                f"an image cell must be a path, a URL or bytes, got {type(cell).__name__}"
            )


def _file(path: Path) -> Image:
    try:
        stat = path.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f"image file not found: {path}") from None
    # Size and modification time stand in for the content, so the file is not read twice.
    identity = f"file:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return Image(identity, lambda: BinaryContent.from_path(path))


def _media_type(data: bytes) -> str:
    for signature, media_type in _SIGNATURES:
        if data.startswith(signature):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("image bytes are not a PNG, JPEG, GIF or WebP image")
