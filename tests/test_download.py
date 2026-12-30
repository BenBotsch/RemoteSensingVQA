import hashlib
import json
from pathlib import Path

import pytest

from rsvqa import dataset, download


def test_fetch_keeps_only_files_with_the_pinned_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "a.json").write_bytes(b"right")
    pinned = tmp_path / "checksums.json"
    pinned.write_text(json.dumps({"a.json": hashlib.sha256(b"right").hexdigest()}))
    monkeypatch.setattr(dataset, "CHECKSUMS", pinned)
    monkeypatch.setattr(download, "CHECKSUMS", pinned)

    download.fetch(target, source.as_uri())
    assert (target / "a.json").read_bytes() == b"right"

    (target / "a.json").unlink()
    (source / "a.json").write_bytes(b"wrong")
    with pytest.raises(ValueError, match=r"a\.json"):
        download.fetch(target, source.as_uri())
    assert not (target / "a.json").exists()
