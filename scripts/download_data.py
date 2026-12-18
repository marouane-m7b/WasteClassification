"""Download and verify the upstream TrashNet archive."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "dataset-resized.zip"
SOURCE = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected TrashNet checksum: {path}")


if __name__ == "__main__":
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".part")
        try:
            urlretrieve(SOURCE, temporary)
            verify(temporary)
            temporary.replace(ARCHIVE)
        finally:
            temporary.unlink(missing_ok=True)
    verify(ARCHIVE)
    print(f"Verified {ARCHIVE}")
