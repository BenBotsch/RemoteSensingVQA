"""Fetch the pinned dataset files from Zenodo."""

import argparse
import json
import urllib.request
from pathlib import Path

from rsvqa.dataset import CHECKSUMS, DATA, verify

RECORD = "https://zenodo.org/records/6344334/files"


def fetch(directory: Path, base_url: str = RECORD) -> None:
    """Download every missing file; a file counts only once its SHA-256 matched."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in json.loads(CHECKSUMS.read_text(encoding="utf-8")):
        target = directory / name
        if not target.exists():
            print(f"downloading {name}", flush=True)
            partial = directory / f"{name}.part"
            urllib.request.urlretrieve(f"{base_url}/{name}", partial)
            verify(directory, {name: partial})
            partial.replace(target)
        else:
            verify(directory, [name])


def main() -> None:
    """Write the files to ``data/rsvqa-lr``."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    fetch(DATA)


if __name__ == "__main__":
    main()
